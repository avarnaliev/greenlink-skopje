"""Data-shape helpers for SQLite materialization and SQL sessions (Package C, 25.11.2026).

Provides:
- Unconditional non-partial B-tree indexing (without ANALYZE) for GTFS join keys (`create_gtfs_indexes`).
- General deterministic long-table detection (`analyze_long_tables`), schema notes (`format_long_table_note`,
  `format_long_table_compact_note`), and lossless automatic wide `PIVOT` helper views (`register_wide_views`).
"""

from __future__ import annotations

import functools
import re
import sqlite3
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING

from genai_skopje.packing import PackingSettings, estimate_tokens, load_packing_settings
from genai_skopje.sql.store import (
    _DEFAULT_KEY_EXACT_NAMES,
    _DEFAULT_KEY_PREFIXES,
    _DEFAULT_KEY_SUFFIXES,
    ColumnMeta,
    _is_auto_index_key_col,
    _quote,
    sanitize_ident,
)

if TYPE_CHECKING:  # pragma: no cover
    from genai_skopje.sql.engine import SessionTable

GTFS_JOIN_KEY_COLS: tuple[str, ...] = ("trip_id", "stop_id", "service_id", "route_id")
GTFS_JOIN_KEY_SET: frozenset[str] = frozenset(GTFS_JOIN_KEY_COLS)

_GTFS_RAW_STEMS: frozenset[str] = frozenset({
    "trips", "stop_times", "routes", "stops", "calendar", "calendar_dates",
    "agency", "shapes", "frequencies", "transfers", "feed_info",
})
_AUX_ORIGINAL_NAMES: frozenset[str] = frozenset({"notes", "markers"})
_SURROGATE_ROW_COLS: frozenset[str] = frozenset({
    "id", "row_id", "rowid", "obs_id", "record_id", "seq", "index", "idx", "row_num", "rownum", "unnamed_0",
})
_COORD_EXACT: frozenset[str] = frozenset({
    "x", "y", "lat", "lon", "lng", "latitude", "longitude", "easting", "northing",
})
_COORD_SUFFIXES: tuple[str, ...] = (
    "_lat", "_lon", "_lng", "_latitude", "_longitude", "_easting", "_northing",
)
_EXCLUDED_ENTITY_NAMES: frozenset[str] = frozenset({
    "_row", "geom_type", "geometry_type", "geom", "geom_wkt", "wkt", "geometry", "unit", "units",
})
_EXCLUDED_PIVOT_KEY_NAMES: frozenset[str] = frozenset({
    *_EXCLUDED_ENTITY_NAMES, "_block", "row_label",
})
_UNIT_SYMBOLS: frozenset[str] = frozenset({
    "m", "m2", "m\u00b2", "m3", "m\u00b3", "cm", "mm", "km", "km2", "km\u00b2", "ha", "%", "pct",
    "kg", "g", "mg", "t", "kt", "mt", "s", "ms", "min", "h", "hr", "hrs",
    "w", "kw", "mw", "gw", "wh", "kwh", "mwh", "gwh", "j", "kj", "mj", "gj", "tj",
    "pa", "kpa", "mpa", "bar", "c", "k", "degc", "\u00b0c", "f", "rad", "deg",
    "l", "ml", "hl", "eur", "usd", "gbp", "mkd", "fte", "foot", "ft", "in", "yd", "mi",
})
_YEAR_TEXT_RE = re.compile(r"^(?:19|20)\d{2}(?:[-/]\d{2,4}|\s*Q[1-4])?$", re.IGNORECASE)
_TEMPORAL_STR_RE = re.compile(
    r"^(?:"
    r"(?:19|20)\d{2}[-/.](?:0?[1-9]|1[0-2])[-/.](?:0?[1-9]|[12]\d|3[01])"
    r"(?:[T ]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?"
    r"|(?:0?[1-9]|[12]\d|3[01])[/. -](?:0?[1-9]|1[0-2])[/. -](?:19|20)\d{2}"
    r"(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?"
    r"|(?:0?[1-9]|1[0-2])[/.](?:0?[1-9]|[12]\d|3[01])[/.](?:19|20)\d{2}"
    r"(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?"
    r"|(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d(?:\.\d+)?)?(?:\s*(?:AM|PM))?"
    r")$",
    re.IGNORECASE,
)
_NUM_STR_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_INT_LIT_RE = re.compile(r"^[+-]?\d+$")
_ASCII_ALNUM_RE = re.compile(r"[A-Za-z0-9]")
_SAMPLE_LIMIT = 5000
_DEFAULT_MAX_WIDE_COLS = 48
_DEFAULT_MAX_EAV_COLS = 24
_DEFAULT_MAX_ENT_CANDS = 12
_DEFAULT_YEAR_MIN_RATIO = 1.5
_DEFAULT_YEAR_MIN_DISTINCT = 0.85
_DEFAULT_EAV_MIN_RATIO = 1.8
_DEFAULT_EAV_MIN_DISTINCT = 0.9
_DEFAULT_EAV_MIN_AVG_KEYS = 2.0
_DEFAULT_EAV_MIN_GRID_FILL = 2.0 / 3.0
_DEFAULT_EAV_MIN_REPEAT_SHARE = 0.5
DEFAULT_FULL_BUDGET_SHARE = 0.65


@dataclass(frozen=True)
class LongTableInfo:
    sql_name: str
    kind: str  # "year_rows" | "eav"
    entity_cols: tuple[str, ...]
    key_col: str
    key_sql_type: str
    value_cols: tuple[str, ...]
    distinct_keys: tuple[str, ...]
    wide_view_name: str = ""
    wide_view_cols: tuple[str, ...] = ()
    wide_col_map: tuple[tuple[str, str], ...] = ()


def create_gtfs_indexes(conn: sqlite3.Connection, table_name: str, cols_meta: Sequence[ColumnMeta]) -> int:
    """Creates non-partial B-tree indexes on GTFS key columns without running ANALYZE."""
    by_low = {c.name.lower(): c.name for c in cols_meta if c.name != "_row"}
    present_keys = [k for k in GTFS_JOIN_KEY_COLS if k in by_low]
    if not present_keys:
        return 0
    has_trip_seq = "trip_id" in by_low and "stop_sequence" in by_low
    has_svc_date = "service_id" in by_low and "date" in by_low
    qtbl = _quote(table_name)
    created = 0
    for key in present_keys:
        if key == "trip_id" and has_trip_seq:
            continue
        idx_name = f"idx_gtfs_{table_name}_{key}"
        conn.execute(f"CREATE INDEX IF NOT EXISTS {_quote(idx_name)} ON {qtbl} ({_quote(by_low[key])})")
        created += 1
    if has_trip_seq:
        idx_seq = f"idx_gtfs_{table_name}_trip_id_stop_sequence"
        conn.execute(
            f"CREATE INDEX IF NOT EXISTS {_quote(idx_seq)} ON {qtbl} "
            f"({_quote(by_low['trip_id'])}, {_quote(by_low['stop_sequence'])})"
        )
        created += 1
    if has_svc_date:
        idx_dt = f"idx_gtfs_{table_name}_service_id_date"
        conn.execute(
            f"CREATE INDEX IF NOT EXISTS {_quote(idx_dt)} ON {qtbl} "
            f"({_quote(by_low['service_id'])}, {_quote(by_low['date'])})"
        )
        created += 1
    return created


def _is_coord_col(cn: str) -> bool:
    return cn in _COORD_EXACT or cn.endswith(_COORD_SUFFIXES) or cn.startswith(("geom_", "bbox_"))


def _table_stem(st: SessionTable) -> str:
    if st.meta.member_path:
        return sanitize_ident(Path(st.meta.member_path).stem, "table")
    return st.meta.name.lower()


def _is_surrogate_counter(col: ColumnMeta, col_vals: Sequence[object]) -> bool:
    if col.sql_type != "INTEGER" or col.name.lower() not in _SURROGATE_ROW_COLS:
        return False
    nums = [v for v in col_vals if isinstance(v, int) and not isinstance(v, bool)]
    if len(nums) != len(col_vals) or len(set(nums)) != len(nums):
        return False
    return min(nums) in (0, 1) and max(nums) <= len(nums) + 1


def _is_year_col_header(col: ColumnMeta) -> bool:
    hdr = (col.original or col.name).strip().removeprefix("c_").removeprefix("C_")
    return bool(hdr) and _YEAR_TEXT_RE.fullmatch(hdr) is not None


def _detect_year_keys(
    col: ColumnMeta,
    col_vals: Sequence[object],
    *,
    key_exact_names: tuple[str, ...],
    key_suffixes: tuple[str, ...],
    key_prefixes: tuple[str, ...],
) -> tuple[str, ...] | None:
    cn = col.name.lower()
    if cn in _EXCLUDED_PIVOT_KEY_NAMES or _is_coord_col(cn) or _is_auto_index_key_col(
        cn, key_exact_names, key_suffixes, key_prefixes
    ):
        return None
    non_null = [v for v in col_vals if v is not None]
    if len(non_null) < 2 or len(non_null) * 2 < len(col_vals):
        return None
    if col.sql_type == "INTEGER":
        if not all(isinstance(v, int) and not isinstance(v, bool) and 1900 <= v <= 2100 for v in non_null):
            return None
        distinct = tuple(str(y) for y in sorted({int(v) for v in non_null}))
    elif col.sql_type == "TEXT":
        strs = [str(v).strip() for v in non_null]
        if not all(s and _YEAR_TEXT_RE.fullmatch(s) is not None for s in strs):
            return None
        distinct = tuple(sorted(set(strs), key=lambda s: (int(s[:4]), s)))
    else:
        return None
    return distinct if 2 <= len(distinct) <= 120 else None


def _has_unique_coordinates(cols: Sequence[ColumnMeta], rows: Sequence[tuple[object, ...]]) -> bool:
    if any(c.name.lower() in ("geom_type", "geometry_type", "geom", "geom_wkt") for c in cols):
        return True
    coord_idxs = [
        i for i, c in enumerate(cols)
        if _is_coord_col(c.name.lower())
    ]
    if len(coord_idxs) < 2:
        return False
    pts = {
        tuple(r[i] for i in coord_idxs)
        for r in rows
        if all(r[i] is not None for i in coord_idxs)
    }
    return len(pts) == len(rows)


def _eval_entity_combo(
    e_idxs: tuple[int, ...],
    *,
    col_codes: Sequence[Sequence[int]],
    k_codes: Sequence[int],
    valid_ridxs: Sequence[int],
    n_rows: int,
    distinct_counts: Sequence[int],
    k_card: int,
    min_ratio: float,
    min_distinct_ratio: float,
    allow_single_entity: bool,
    is_eav: bool,
    avg_f: Fraction,
    fill_f: Fraction,
    rep_f: Fraction,
) -> int | None:
    n_valid_ent = 0
    ek_packed: set[int] = set()
    if len(e_idxs) == 1:
        ec_col = col_codes[e_idxs[0]]
        for r_i in valid_ridxs:
            ec = ec_col[r_i]
            if ec >= 0:
                n_valid_ent += 1
                ek_packed.add(ec * k_card + k_codes[r_i])
    else:
        ec1_col = col_codes[e_idxs[0]]
        ec2_col = col_codes[e_idxs[1]]
        c2_card = distinct_counts[e_idxs[1]]
        for r_i in valid_ridxs:
            ec1 = ec1_col[r_i]
            ec2 = ec2_col[r_i]
            if ec1 >= 0 and ec2 >= 0:
                n_valid_ent += 1
                ek_packed.add((ec1 * c2_card + ec2) * k_card + k_codes[r_i])
    if n_valid_ent * 5 < n_rows * 4:
        return None
    n_ek = len(ek_packed)
    if n_ek < min_distinct_ratio * n_rows:
        return None
    if is_eav and len(e_idxs) == 2 and n_ek < n_valid_ent:
        return None
    ent_deg = Counter(p // k_card for p in ek_packed)
    n_ent = len(ent_deg)
    if n_ent == 1:
        return n_ek if (allow_single_entity and n_rows >= 3 and n_ek == n_rows) else None
    if n_ent >= n_ek or n_rows < max(2, int(n_ent * min_ratio)):
        return None
    if is_eav:
        key_deg = Counter(p % k_card for p in ek_packed)
        k_used = len(key_deg)
        if (
            n_ek * avg_f.denominator < n_ent * avg_f.numerator
            or n_ek * fill_f.denominator < n_ent * k_used * fill_f.numerator
            or sum(1 for deg in ent_deg.values() if deg >= 2) * rep_f.denominator < n_ent * rep_f.numerator
            or sum(1 for dk in key_deg.values() if dk >= 2) * rep_f.denominator < k_used * rep_f.numerator
        ):
            return None
    return n_ek


def _best_entity_combo(
    cand_idxs: Sequence[int],
    cols: Sequence[ColumnMeta],
    col_codes: Sequence[Sequence[int]],
    k_idx: int,
    *,
    n_total: int,
    nn_counts: Sequence[int],
    distinct_counts: Sequence[int],
    max_ent_cands: int = _DEFAULT_MAX_ENT_CANDS,
    min_ratio: float,
    min_distinct_ratio: float,
    allow_single_entity: bool,
    is_eav: bool = False,
    eav_min_avg_keys: float = _DEFAULT_EAV_MIN_AVG_KEYS,
    eav_min_grid_fill: float = _DEFAULT_EAV_MIN_GRID_FILL,
    eav_min_repeat_share: float = _DEFAULT_EAV_MIN_REPEAT_SHARE,
    required_idx: int | None = None,
    non_solo_idxs: frozenset[int] = frozenset(),
) -> tuple[tuple[str, ...], int] | None:
    k_codes = col_codes[k_idx]
    valid_ridxs: Sequence[int] = (
        range(n_total)
        if nn_counts[k_idx] == n_total
        else [r_i for r_i, kc in enumerate(k_codes) if kc >= 0]
    )
    n_rows = len(valid_ridxs)
    eff_min_distinct = 1.0 if required_idx is not None else min_distinct_ratio
    usable = [
        *([required_idx] if required_idx is not None else []),
        *(
            i for i in cand_idxs
            if i != required_idx and distinct_counts[i] > 0 and nn_counts[i] * 5 >= n_total * 4
        ),
    ][:max_ent_cands]
    if not usable:
        return None
    k_card = max(1, distinct_counts[k_idx])
    avg_f = Fraction(eav_min_avg_keys).limit_denominator(1_000_000)
    fill_f = Fraction(eav_min_grid_fill).limit_denominator(1_000_000)
    rep_f = Fraction(eav_min_repeat_share).limit_denominator(1_000_000)

    best_1: tuple[int, tuple[str, ...]] | None = None
    for idx in ((required_idx,) if required_idx is not None else usable):
        if idx in non_solo_idxs:
            continue
        c_i = distinct_counts[idx]
        if (c_i == 1 and not allow_single_entity) or (
            c_i > 1 and (c_i >= n_rows or c_i * k_card < eff_min_distinct * n_rows)
        ):
            continue
        ek_cnt = _eval_entity_combo(
            (idx,),
            col_codes=col_codes,
            k_codes=k_codes,
            valid_ridxs=valid_ridxs,
            n_rows=n_rows,
            distinct_counts=distinct_counts,
            k_card=k_card,
            min_ratio=min_ratio,
            min_distinct_ratio=eff_min_distinct,
            allow_single_entity=allow_single_entity,
            is_eav=is_eav,
            avg_f=avg_f,
            fill_f=fill_f,
            rep_f=rep_f,
        )
        if ek_cnt is not None and (best_1 is None or ek_cnt > best_1[0]):
            best_1 = (ek_cnt, (cols[idx].name,))
    if best_1 is not None and best_1[0] == n_rows:
        return best_1[1], best_1[0]

    best_2: tuple[int, tuple[str, ...]] | None = None
    for pos, i1 in enumerate(usable[:1] if required_idx is not None else usable):
        for i2 in usable[pos + 1:]:
            if distinct_counts[i1] * distinct_counts[i2] * k_card < eff_min_distinct * n_rows:
                continue
            pair = (i1, i2) if i1 < i2 else (i2, i1)
            ek_cnt = _eval_entity_combo(
                pair,
                col_codes=col_codes,
                k_codes=k_codes,
                valid_ridxs=valid_ridxs,
                n_rows=n_rows,
                distinct_counts=distinct_counts,
                k_card=k_card,
                min_ratio=min_ratio,
                min_distinct_ratio=eff_min_distinct,
                allow_single_entity=allow_single_entity,
                is_eav=is_eav,
                avg_f=avg_f,
                fill_f=fill_f,
                rep_f=rep_f,
            )
            if ek_cnt is not None and (best_2 is None or ek_cnt > best_2[0]):
                best_2 = (ek_cnt, (cols[pair[0]].name, cols[pair[1]].name))

    if best_1 is not None and best_2 is not None:
        return (best_2[1], best_2[0]) if best_2[0] > best_1[0] else (best_1[1], best_1[0])
    if best_1 is not None:
        return best_1[1], best_1[0]
    if best_2 is not None:
        return best_2[1], best_2[0]
    return None


def _has_nested_sample_collision(
    e_names: tuple[str, ...],
    k_idx: int,
    *,
    cols: Sequence[ColumnMeta],
    col_codes: Sequence[Sequence[int]],
    surrogate_idxs: set[int],
    measure_set: set[int],
    is_eav: bool,
    key_exact_names: tuple[str, ...],
    key_suffixes: tuple[str, ...],
    key_prefixes: tuple[str, ...],
) -> bool:
    e_idxs = [i for i, c in enumerate(cols) if c.name in e_names]
    k_codes = col_codes[k_idx]
    valid_ridxs = [r_i for r_i, kc in enumerate(k_codes) if kc >= 0]
    for c_idx, col in enumerate(cols):
        cn = col.name.lower()
        if (
            c_idx in e_idxs
            or c_idx == k_idx
            or c_idx in surrogate_idxs
            or c_idx in measure_set
            or cn in _EXCLUDED_ENTITY_NAMES
            or _is_coord_col(cn)
            or cn.endswith(("_sec", "_iso"))
        ):
            continue
        if not (
            col.sql_type == "TEXT"
            or cn == "_block"
            or (
                col.sql_type == "INTEGER"
                and cn != "id"
                and _is_auto_index_key_col(cn, key_exact_names, key_suffixes, key_prefixes)
            )
        ):
            continue
        c_codes = col_codes[c_idx]
        ent_vals = {
            tuple(col_codes[ei][r_i] for ei in e_idxs)
            for r_i in valid_ridxs
            if c_codes[r_i] >= 0 and all(col_codes[ei][r_i] >= 0 for ei in e_idxs)
        }
        ent_pairs = {
            (*tuple(col_codes[ei][r_i] for ei in e_idxs), c_codes[r_i])
            for r_i in valid_ridxs
            if c_codes[r_i] >= 0 and all(col_codes[ei][r_i] >= 0 for ei in e_idxs)
        }
        key_vals = {k_codes[r_i] for r_i in valid_ridxs if c_codes[r_i] >= 0}
        key_pairs = {(k_codes[r_i], c_codes[r_i]) for r_i in valid_ridxs if c_codes[r_i] >= 0}
        if len(ent_pairs) > len(ent_vals) and (
            not is_eav or cn in ("_block", "row_label") or len(key_pairs) > len(key_vals)
        ):
            return True
    return False


def _analyze_single_table(
    conn: sqlite3.Connection,
    st: SessionTable,
    *,
    long_max_keys: int,
    long_max_eav_cols: int = _DEFAULT_MAX_EAV_COLS,
    long_max_ent_cands: int = _DEFAULT_MAX_ENT_CANDS,
    long_year_min_ratio: float = _DEFAULT_YEAR_MIN_RATIO,
    long_year_min_distinct: float = _DEFAULT_YEAR_MIN_DISTINCT,
    long_eav_min_ratio: float = _DEFAULT_EAV_MIN_RATIO,
    long_eav_min_distinct: float = _DEFAULT_EAV_MIN_DISTINCT,
    long_eav_min_avg_keys: float = _DEFAULT_EAV_MIN_AVG_KEYS,
    long_eav_min_grid_fill: float = _DEFAULT_EAV_MIN_GRID_FILL,
    long_eav_min_repeat_share: float = _DEFAULT_EAV_MIN_REPEAT_SHARE,
    sample_limit: int,
    key_exact_names: tuple[str, ...],
    key_suffixes: tuple[str, ...],
    key_prefixes: tuple[str, ...],
) -> LongTableInfo | None:
    cols = st.meta.columns
    if len(cols) < 3 or st.meta.row_count < 2:
        return None
    rows = conn.execute(f"SELECT * FROM {_quote(st.sql_name)} LIMIT ?", (sample_limit,)).fetchall()
    n_total = len(rows)
    if n_total < 2:
        return None

    col_values = list(map(list, zip(*rows)))
    col_codes: list[list[int]] = []
    col_uniques: list[list[object]] = []
    nn_counts: list[int] = []
    distinct_counts: list[int] = []
    for i, c in enumerate(cols):
        vals_i = col_values[i]
        raw_distinct = dict.fromkeys(vals_i)
        uniques_i: list[object] = []
        raw_to_code: dict[object, int] = {}
        if c.sql_type == "TEXT":
            vocab_txt: dict[str, int] = {}
            for rv in raw_distinct:
                s = str(rv).strip() if rv is not None else ""
                if not s:
                    raw_to_code[rv] = -1
                else:
                    code = vocab_txt.get(s)
                    if code is None:
                        code = len(uniques_i)
                        vocab_txt[s] = code
                        uniques_i.append(s)
                    raw_to_code[rv] = code
        else:
            for rv in raw_distinct:
                if rv is None:
                    raw_to_code[rv] = -1
                else:
                    raw_to_code[rv] = len(uniques_i)
                    uniques_i.append(rv)
        codes_i = list(map(raw_to_code.__getitem__, vals_i))
        col_codes.append(codes_i)
        col_uniques.append(uniques_i)
        nn_counts.append(n_total - codes_i.count(-1))
        distinct_counts.append(len(uniques_i))
    surrogate_idxs = {i for i, c in enumerate(cols) if _is_surrogate_counter(c, col_values[i])}

    year_candidates: list[tuple[int, tuple[str, ...]]] = []
    for i, c in enumerate(cols):
        if i in surrogate_idxs:
            continue
        yk = _detect_year_keys(
            c, col_values[i],
            key_exact_names=key_exact_names, key_suffixes=key_suffixes, key_prefixes=key_prefixes,
        )
        if yk is not None:
            year_candidates.append((i, yk))
    year_idxs = {i for i, _ in year_candidates}

    measure_idxs: list[int] = []
    for i, c in enumerate(cols):
        if i in surrogate_idxs or i in year_idxs:
            continue
        cn = c.name.lower()
        if c.sql_type not in ("INTEGER", "REAL") or cn in ("_row", "_block") or _is_coord_col(cn) or cn.endswith("_sec"):
            continue
        if cn == "id" or cn.endswith("_id"):
            continue
        if c.sql_type == "INTEGER" and _is_auto_index_key_col(cn, key_exact_names, key_suffixes, key_prefixes):
            continue
        if nn_counts[i] > 0:
            measure_idxs.append(i)
    if not measure_idxs:
        return None
    measure_set = set(measure_idxs)

    col_names_low = {c.name.lower() for c in cols}
    temporal_idxs: set[int] = set()
    for i, c in enumerate(cols):
        if c.sql_type != "TEXT" or nn_counts[i] == 0:
            continue
        cn_i = c.name.lower()
        if (
            f"{cn_i}_sec" in col_names_low
            or f"{cn_i}_iso" in col_names_low
            or (
                any(u_temp := [_TEMPORAL_STR_RE.fullmatch(str(u)) is not None for u in col_uniques[i]])
                and sum(1 for cd in col_codes[i] if cd >= 0 and u_temp[cd]) * 5 >= nn_counts[i] * 4
            )
        ):
            temporal_idxs.add(i)
    temporal_fset = frozenset(temporal_idxs)

    block_idx = next((i for i, c in enumerate(cols) if c.name.lower() == "_block"), None)
    multi_block = (
        block_idx is not None and distinct_counts[block_idx] >= 2 and nn_counts[block_idx] * 5 >= n_total * 4
    )
    req_ent_idx = block_idx if multi_block else None

    unique_entity_cols: set[str] = set()
    for i, c in enumerate(cols):
        if i in surrogate_idxs or i in year_idxs or i in measure_set:
            continue
        cn = c.name.lower()
        if (
            cn == "_row"
            or _is_coord_col(cn)
            or cn in ("geom", "geom_wkt", "wkt", "geometry")
            or cn.endswith(("_sec", "_iso"))
        ):
            continue
        is_ent_type = c.sql_type == "TEXT" or cn == "_block" or (
            c.sql_type == "INTEGER" and _is_auto_index_key_col(cn, key_exact_names, key_suffixes, key_prefixes)
        )
        if is_ent_type and nn_counts[i] == n_total and distinct_counts[i] == n_total:
            unique_entity_cols.add(c.name)

    val_col_names = tuple(cols[i].name for i in measure_idxs)

    # Pattern A: years or periods stored as rows.
    for y_idx, y_keys in year_candidates:
        y_col = cols[y_idx]
        if not multi_block and not unique_entity_cols and nn_counts[y_idx] == n_total and len(y_keys) == n_total:
            return LongTableInfo(
                sql_name=st.sql_name,
                kind="year_rows",
                entity_cols=(),
                key_col=y_col.name,
                key_sql_type=y_col.sql_type,
                value_cols=val_col_names,
                distinct_keys=y_keys,
            )
        if not unique_entity_cols:
            ent_cands = [
                i for i, c in enumerate(cols)
                if i not in surrogate_idxs and i != y_idx and i not in measure_set
                and c.name.lower() not in _EXCLUDED_ENTITY_NAMES and not _is_coord_col(c.name.lower())
                and not c.name.lower().endswith(("_sec", "_iso"))
                and (
                    c.sql_type == "TEXT"
                    or c.name.lower() == "_block"
                    or (c.sql_type == "INTEGER" and _is_auto_index_key_col(
                        c.name.lower(), key_exact_names, key_suffixes, key_prefixes
                    ))
                )
            ]
            combo = _best_entity_combo(
                ent_cands, cols, col_codes, y_idx,
                n_total=n_total, nn_counts=nn_counts, distinct_counts=distinct_counts, max_ent_cands=long_max_ent_cands,
                min_ratio=long_year_min_ratio, min_distinct_ratio=long_year_min_distinct, allow_single_entity=False,
                is_eav=False, required_idx=req_ent_idx,
            )
            if combo is not None and multi_block and _has_nested_sample_collision(
                combo[0], y_idx, cols=cols, col_codes=col_codes, surrogate_idxs=surrogate_idxs,
                measure_set=measure_set, is_eav=False, key_exact_names=key_exact_names,
                key_suffixes=key_suffixes, key_prefixes=key_prefixes,
            ):
                combo = None
            if combo is not None:
                return LongTableInfo(
                    sql_name=st.sql_name,
                    kind="year_rows",
                    entity_cols=combo[0],
                    key_col=y_col.name,
                    key_sql_type=y_col.sql_type,
                    value_cols=val_col_names,
                    distinct_keys=y_keys,
                )

    # Pattern B: Entity-Attribute-Value (measure/quantity names stored as rows).
    if (
        len(cols) > long_max_eav_cols
        or _has_unique_coordinates(cols, rows)
        or (len(measure_idxs) >= 2 and all(_is_year_col_header(cols[i]) for i in measure_idxs))
    ):
        return None
    best_b: tuple[tuple[int, int, int], LongTableInfo] | None = None
    for k_idx, k_col in enumerate(cols):
        if k_col.sql_type != "TEXT" or k_idx in surrogate_idxs or k_idx in temporal_fset:
            continue
        k_low = k_col.name.lower()
        if (
            k_low in _EXCLUDED_PIVOT_KEY_NAMES
            or _is_coord_col(k_low)
            or _is_auto_index_key_col(k_low, key_exact_names, key_suffixes, key_prefixes)
        ):
            continue
        if nn_counts[k_idx] < 2 or nn_counts[k_idx] * 5 < n_total * 4:
            continue
        seen_k: list[str] = []
        valid_k = True
        for u in col_uniques[k_idx]:
            s = str(u)
            if len(s) > 60 or _NUM_STR_RE.fullmatch(s) is not None:
                valid_k = False
                break
            seen_k.append(s)
            if len(seen_k) > long_max_keys:
                break
        if not valid_k or not (2 <= len(seen_k) <= long_max_keys):
            continue
        if all(s.lower() in _UNIT_SYMBOLS for s in seen_k):
            continue

        other_unique = unique_entity_cols - {k_col.name}
        if other_unique:
            continue
        allow_one = k_col.name in unique_entity_cols
        if k_col.name in unique_entity_cols and n_total < 3:
            continue

        ent_cands_b = [
            i for i, c in enumerate(cols)
            if i != k_idx and i not in surrogate_idxs and i not in measure_set
            and c.name.lower() not in _EXCLUDED_ENTITY_NAMES and not _is_coord_col(c.name.lower())
            and not c.name.lower().endswith(("_sec", "_iso"))
            and (
                c.sql_type == "TEXT"
                or c.name.lower() == "_block"
                or (c.sql_type == "INTEGER" and _is_auto_index_key_col(
                    c.name.lower(), key_exact_names, key_suffixes, key_prefixes
                ))
            )
            and (not allow_one or distinct_counts[i] == 1)
        ]
        combo_b = _best_entity_combo(
            ent_cands_b, cols, col_codes, k_idx,
            n_total=n_total, nn_counts=nn_counts, distinct_counts=distinct_counts, max_ent_cands=long_max_ent_cands,
            min_ratio=long_eav_min_ratio, min_distinct_ratio=long_eav_min_distinct, allow_single_entity=True,
            is_eav=True,
            eav_min_avg_keys=long_eav_min_avg_keys,
            eav_min_grid_fill=long_eav_min_grid_fill,
            eav_min_repeat_share=long_eav_min_repeat_share,
            required_idx=req_ent_idx,
            non_solo_idxs=temporal_fset,
        )
        if combo_b is None:
            continue
        if multi_block and _has_nested_sample_collision(
            combo_b[0], k_idx, cols=cols, col_codes=col_codes, surrogate_idxs=surrogate_idxs,
            measure_set=measure_set, is_eav=True, key_exact_names=key_exact_names,
            key_suffixes=key_suffixes, key_prefixes=key_prefixes,
        ):
            continue
        if st.meta.row_count > n_total:
            qtbl_b = _quote(st.sql_name)
            qk_b = _quote(k_col.name)
            full_k_rows = conn.execute(
                f"SELECT {qk_b} FROM {qtbl_b} WHERE {qk_b} IS NOT NULL AND trim({qk_b}) != '' "
                f"GROUP BY trim({qk_b}) ORDER BY MIN(_row) LIMIT ?",
                (long_max_keys + 1,),
            ).fetchall()
            seen_full = [str(r[0]).strip() for r in full_k_rows]
            if not (2 <= len(seen_full) <= long_max_keys) or any(
                len(s) > 60 or _NUM_STR_RE.fullmatch(s) is not None for s in seen_full
            ):
                continue
            seen_k = seen_full
        e_names, ek_distinct = combo_b
        is_coarse = k_low.endswith(("_kind", "_type", "_set", "_group", "_category"))
        prio = (ek_distinct, 0 if is_coarse else 1, -k_idx)
        cand_info = LongTableInfo(
            sql_name=st.sql_name,
            kind="eav",
            entity_cols=e_names,
            key_col=k_col.name,
            key_sql_type=k_col.sql_type,
            value_cols=val_col_names,
            distinct_keys=tuple(seen_k),
        )
        if best_b is None or prio > best_b[0]:
            best_b = (prio, cand_info)

    return best_b[1] if best_b is not None else None


class _ConnBox:
    __slots__ = ("conn", "st")

    def __init__(self, conn: sqlite3.Connection, st: SessionTable) -> None:
        self.conn: sqlite3.Connection | None = conn
        self.st: SessionTable | None = st

    def __hash__(self) -> int:
        return 0

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _ConnBox)


@functools.lru_cache(maxsize=1024)
def _analyze_table_cached(
    db_sig: tuple[str, int, int, str, int, tuple[ColumnMeta, ...]],
    box: _ConnBox,
    *,
    long_max_keys: int,
    long_max_eav_cols: int,
    long_max_ent_cands: int,
    long_year_min_ratio: float,
    long_year_min_distinct: float,
    long_eav_min_ratio: float,
    long_eav_min_distinct: float,
    long_eav_min_avg_keys: float,
    long_eav_min_grid_fill: float,
    long_eav_min_repeat_share: float,
    sample_limit: int,
    key_exact_names: tuple[str, ...],
    key_suffixes: tuple[str, ...],
    key_prefixes: tuple[str, ...],
) -> LongTableInfo | None:
    _ = db_sig
    assert box.conn is not None and box.st is not None
    return _analyze_single_table(
        box.conn,
        box.st,
        long_max_keys=long_max_keys,
        long_max_eav_cols=long_max_eav_cols,
        long_max_ent_cands=long_max_ent_cands,
        long_year_min_ratio=long_year_min_ratio,
        long_year_min_distinct=long_year_min_distinct,
        long_eav_min_ratio=long_eav_min_ratio,
        long_eav_min_distinct=long_eav_min_distinct,
        long_eav_min_avg_keys=long_eav_min_avg_keys,
        long_eav_min_grid_fill=long_eav_min_grid_fill,
        long_eav_min_repeat_share=long_eav_min_repeat_share,
        sample_limit=sample_limit,
        key_exact_names=key_exact_names,
        key_suffixes=key_suffixes,
        key_prefixes=key_prefixes,
    )


def analyze_long_tables(
    conn: sqlite3.Connection,
    tables: Sequence[SessionTable],
    *,
    source_db_paths: Mapping[str, Path] | None = None,
    gtfs_raw_tables: frozenset[str] = frozenset(),
    long_tables: bool = True,
    long_max_keys: int = 16,
    long_max_eav_cols: int = _DEFAULT_MAX_EAV_COLS,
    long_max_ent_cands: int = _DEFAULT_MAX_ENT_CANDS,
    long_year_min_ratio: float = _DEFAULT_YEAR_MIN_RATIO,
    long_year_min_distinct: float = _DEFAULT_YEAR_MIN_DISTINCT,
    long_eav_min_ratio: float = _DEFAULT_EAV_MIN_RATIO,
    long_eav_min_distinct: float = _DEFAULT_EAV_MIN_DISTINCT,
    long_eav_min_avg_keys: float = _DEFAULT_EAV_MIN_AVG_KEYS,
    long_eav_min_grid_fill: float = _DEFAULT_EAV_MIN_GRID_FILL,
    long_eav_min_repeat_share: float = _DEFAULT_EAV_MIN_REPEAT_SHARE,
    sample_limit: int = _SAMPLE_LIMIT,
    key_exact_names: tuple[str, ...] = _DEFAULT_KEY_EXACT_NAMES,
    key_suffixes: tuple[str, ...] = _DEFAULT_KEY_SUFFIXES,
    key_prefixes: tuple[str, ...] = _DEFAULT_KEY_PREFIXES,
) -> dict[str, LongTableInfo]:
    """Detects year-in-row and EAV long tables across `tables` without provenance side-effects."""
    if not long_tables:
        return {}
    out: dict[str, LongTableInfo] = {}
    kw = dict(
        long_max_keys=long_max_keys,
        long_max_eav_cols=long_max_eav_cols,
        long_max_ent_cands=long_max_ent_cands,
        long_year_min_ratio=long_year_min_ratio,
        long_year_min_distinct=long_year_min_distinct,
        long_eav_min_ratio=long_eav_min_ratio,
        long_eav_min_distinct=long_eav_min_distinct,
        long_eav_min_avg_keys=long_eav_min_avg_keys,
        long_eav_min_grid_fill=long_eav_min_grid_fill,
        long_eav_min_repeat_share=long_eav_min_repeat_share,
        sample_limit=sample_limit,
        key_exact_names=key_exact_names,
        key_suffixes=key_suffixes,
        key_prefixes=key_prefixes,
    )
    for st in tables:
        if (
            st.meta.row_count < 2
            or st.meta.original_name.lower() in _AUX_ORIGINAL_NAMES
            or st.sql_name in gtfs_raw_tables
            or _table_stem(st) in _GTFS_RAW_STEMS
        ):
            continue
        db_path = source_db_paths.get(st.source_id) if source_db_paths is not None else None
        if db_path is not None and db_path.is_file():
            st_stat = db_path.stat()
            db_sig = (
                str(db_path.resolve()),
                st_stat.st_mtime_ns,
                st_stat.st_size,
                st.meta.name,
                st.meta.row_count,
                st.meta.columns,
            )
            box = _ConnBox(conn, st)
            try:
                cached_info = _analyze_table_cached(db_sig, box, **kw)
            finally:
                box.conn = None
                box.st = None
            info = replace(cached_info, sql_name=st.sql_name) if cached_info is not None else None
        else:
            info = _analyze_single_table(conn, st, **kw)
        if info is not None:
            out[st.sql_name] = info
    return out


def _has_ascii_alnum_after_nfkd(text: str) -> bool:
    folded = "".join(ch for ch in unicodedata.normalize("NFKD", text) if unicodedata.category(ch) != "Mn")
    return _ASCII_ALNUM_RE.search(folded) is not None


def _sql_key_literal(val: str, sql_type: str) -> str:
    if sql_type == "INTEGER" and _INT_LIT_RE.fullmatch(val.strip()) is not None:
        return str(int(val.strip()))
    escaped = val.replace("'", "''")
    return f"'{escaped}'"


def _dedup_wide_ident(base: str, used: set[str]) -> str:
    cand = base
    n = 2
    while cand.lower() in used:
        sfx = f"_{n}"
        cand = f"{base[:60 - len(sfx)].rstrip('_')}{sfx}"
        n += 1
    used.add(cand.lower())
    return cand


def format_wide_view_map(info: LongTableInfo) -> str:
    """Formats `{wide_view_name}: col = 'original_key', ...` for every pivoted column."""
    pairs = ", ".join(f"{col} = {orig}" for col, orig in info.wide_col_map)
    return f"{info.wide_view_name}: {pairs}"


def _min_wide_table_block_tokens(st: SessionTable, cand_info: LongTableInfo, packing: PackingSettings) -> int:
    meta = st.meta
    where = f", {meta.member_path or meta.sheet_name}" if (meta.member_path or meta.sheet_name) else ""
    shown_cols = meta.columns[:12] if len(meta.columns) > 28 else meta.columns
    cols_str = ", ".join(f"{c.name} ({c.sql_type})" for c in shown_cols)
    if len(meta.columns) > len(shown_cols):
        cols_str += f", ... (+{len(meta.columns) - len(shown_cols)} other cols; query _manifest)"
    lines = list(filter(None, (
        f"Table {st.sql_name} [{st.source_alias}: {st.original_file}{where}] ({meta.row_count} rows)",
        f"  Title: {meta.title[:180]}" if meta.title else "",
        f"  Unit: {meta.unit}" if meta.unit else "",
        f"  Note: {format_long_table_note(cand_info)}",
        f"  Columns: {cols_str}",
    )))
    return estimate_tokens("\n".join(lines), packing)


def wide_view_fits_schema_budget(
    st: SessionTable,
    cand_info: LongTableInfo,
    tables: Sequence[SessionTable],
    packing: PackingSettings,
    max_tokens: int,
    *,
    full_budget_share: float = DEFAULT_FULL_BUDGET_SHARE,
) -> bool:
    """Whether `st`'s minimal schema block with `cand_info`'s explicit wide-view map fits `max_tokens`."""
    if max_tokens <= 0:
        return False
    tbl_toks = _min_wide_table_block_tokens(st, cand_info, packing)
    if len(tables) <= 1:
        return tbl_toks <= max_tokens
    other_sum = sum(
        estimate_tokens(
            f"Table {t.sql_name} [{t.source_alias}: {t.original_file}] ({t.meta.row_count} rows)\n"
            f"  Columns: {', '.join(f'{c.name} ({c.sql_type})' for c in t.meta.columns[:12])}",
            packing,
        )
        for t in tables
        if t.sql_name != st.sql_name
    )
    if len(tables) <= 6 and tbl_toks + other_sum + 4 * (len(tables) - 1) <= max_tokens:
        return True
    hdr_toks = estimate_tokens(
        f"Note: {len(tables)} tables exist; query `SELECT table_name, title, unit, columns FROM _manifest` "
        f"to inspect any table not expanded below.",
        packing,
    )
    min_other_toks = sum(
        estimate_tokens(f"- {t.sql_name} ({t.meta.row_count} rows)", packing) + 1
        for t in tables
        if t.sql_name != st.sql_name
    ) + 5
    full_cap = max(int(max_tokens * full_budget_share), hdr_toks)
    return hdr_toks + tbl_toks + 4 <= full_cap and hdr_toks + tbl_toks + 4 + min_other_toks <= max_tokens


def register_wide_views(
    conn: sqlite3.Connection,
    tables: Sequence[SessionTable],
    long_map: dict[str, LongTableInfo],
    *,
    used_names: set[str],
    long_table_views: bool = True,
    long_view_max_rows: int = 2000,
    long_max_keys: int = 16,
    long_max_wide_cols: int = _DEFAULT_MAX_WIDE_COLS,
    schema_max_tokens: int = 4500,
    schema_full_budget_share: float = DEFAULT_FULL_BUDGET_SHARE,
    packing: PackingSettings | None = None,
    key_exact_names: tuple[str, ...] = _DEFAULT_KEY_EXACT_NAMES,
    key_suffixes: tuple[str, ...] = _DEFAULT_KEY_SUFFIXES,
    key_prefixes: tuple[str, ...] = _DEFAULT_KEY_PREFIXES,
) -> list[tuple[str, tuple[str, ...], str]]:
    """Creates lossless TEMP VIEW `{table}_wide` for eligible small long tables and updates `long_map`."""
    if not long_table_views or long_view_max_rows <= 0 or schema_max_tokens <= 0 or not long_map:
        return []
    eff_packing = packing if packing is not None else load_packing_settings()
    by_name = {st.sql_name: st for st in tables}
    views_created: list[tuple[str, tuple[str, ...], str]] = []

    for sql_name, info in list(long_map.items()):
        st = by_name.get(sql_name)
        if st is None or not (0 < st.meta.row_count <= long_view_max_rows):
            continue
        if not info.entity_cols or not (1 <= len(info.value_cols) <= 2):
            continue
        qtbl = _quote(sql_name)
        qk = _quote(info.key_col)

        # Lossless guard: no row carrying a numeric value may have a NULL/blank key or NULL entity column.
        val_nonnull_cond = " OR ".join(f"{_quote(vc)} IS NOT NULL" for vc in info.value_cols)
        ent_null_cond = " OR ".join(f"{_quote(ec)} IS NULL" for ec in info.entity_cols)
        (dropped_val_rows,) = conn.execute(
            f"SELECT COUNT(*) FROM {qtbl} "
            f"WHERE ({qk} IS NULL OR trim(CAST({qk} AS TEXT)) = '' OR {ent_null_cond}) "
            f"AND ({val_nonnull_cond})"
        ).fetchone()
        if dropped_val_rows:
            continue

        # Fetch complete ordered distinct keys across the whole table, preserving exact stored strings for `=`.
        k_rows = conn.execute(
            f"SELECT {qk} FROM {qtbl} WHERE {qk} IS NOT NULL GROUP BY {qk} ORDER BY MIN(_row) LIMIT ?",
            (long_max_keys + 1,),
        ).fetchall()
        full_keys = [str(r[0]) for r in k_rows if r[0] is not None and str(r[0]).strip()]
        if info.kind == "year_rows":
            full_keys.sort(key=lambda s: (int(s.strip()[:4]) if s.strip()[:4].isdigit() else 0, s.strip(), s))
        if not (2 <= len(full_keys) <= long_max_keys):
            continue

        # Require that at least half of non-null key rows carry a non-null numeric value.
        total_k, num_k = conn.execute(
            f"SELECT COUNT(*), SUM(CASE WHEN {val_nonnull_cond} THEN 1 ELSE 0 END) "
            f"FROM {qtbl} WHERE {qk} IS NOT NULL"
        ).fetchone()
        if not total_k or (num_k or 0) * 2 < total_k:
            continue

        # Strict lossless uniqueness: every non-null key row must have a unique (entity_cols..., key_col) tuple.
        grp_cols_sql = ", ".join(_quote(c) for c in (*info.entity_cols, info.key_col))
        (distinct_ek,) = conn.execute(
            f"SELECT COUNT(*) FROM (SELECT 1 FROM {qtbl} WHERE {qk} IS NOT NULL GROUP BY {grp_cols_sql})"
        ).fetchone()
        if total_k != distinct_ek:
            continue

        # Inspect remaining non-surrogate text/key columns: reject if GROUP BY entity_cols merges blocks/labels,
        # and preserve 1:1 functionally determined entity labels (e.g. authority name alongside code).
        core_cols = {*info.entity_cols, info.key_col, *info.value_cols}
        ent_grp = ", ".join(_quote(e) for e in info.entity_cols)
        preserved_cols: list[ColumnMeta] = []
        merge_conflict = False
        for col in st.meta.columns:
            cn = col.name.lower()
            if (
                col.name in core_cols
                or cn in _EXCLUDED_ENTITY_NAMES
                or _is_coord_col(cn)
                or cn.endswith(("_sec", "_iso"))
            ):
                continue
            if not (
                col.sql_type == "TEXT"
                or cn == "_block"
                or (
                    col.sql_type == "INTEGER"
                    and cn != "id"
                    and _is_auto_index_key_col(cn, key_exact_names, key_suffixes, key_prefixes)
                )
            ):
                continue
            qc = _quote(col.name)
            clean_expr = f"NULLIF(trim(CAST({qc} AS TEXT)), '')" if col.sql_type == "TEXT" else qc
            max_per_ent, non_empty_c = conn.execute(
                f"SELECT MAX(cnt), SUM(nn) FROM ("
                f"SELECT COUNT(DISTINCT {clean_expr}) AS cnt, COUNT({clean_expr}) AS nn "
                f"FROM {qtbl} WHERE {qk} IS NOT NULL GROUP BY {ent_grp})"
            ).fetchone()
            is_key_attr = False
            if (max_per_ent or 0) > 1 and info.kind == "eav" and cn not in ("_block", "row_label"):
                (max_per_key,) = conn.execute(
                    f"SELECT MAX(cnt) FROM ("
                    f"SELECT COUNT(DISTINCT {clean_expr}) AS cnt "
                    f"FROM {qtbl} WHERE {qk} IS NOT NULL GROUP BY {qk})"
                ).fetchone()
                is_key_attr = (max_per_key or 0) <= 1
            if (max_per_ent or 0) > 1:
                if is_key_attr:
                    continue
                merge_conflict = True
                break
            if non_empty_c:
                preserved_cols.append(col)
        if merge_conflict:
            continue
        if len(info.entity_cols) + len(preserved_cols) + len(info.value_cols) * len(full_keys) > long_max_wide_cols:
            continue

        used_vcols = {"_row", *(e.lower() for e in info.entity_cols)}
        select_exprs = [_quote(e) for e in info.entity_cols]
        out_vcols = list(info.entity_cols)
        for p_col in preserved_cols:
            kept_col = _dedup_wide_ident(p_col.name, used_vcols)
            out_vcols.append(kept_col)
            select_exprs.append(f"MAX({_quote(p_col.name)}) AS {_quote(kept_col)}")
        col_map: list[tuple[str, str]] = []
        single_val = len(info.value_cols) == 1
        anon_seq = 0
        for k_val in full_keys:
            k_clean = k_val.strip()
            has_ascii = _has_ascii_alnum_after_nfkd(k_clean)
            if not has_ascii:
                anon_seq += 1
            lit = _sql_key_literal(k_val, info.key_sql_type)
            escaped_k = k_val.replace("'", "''")
            for v_col in info.value_cols:
                if single_val:
                    if not has_ascii:
                        while f"c_{anon_seq}" in used_vcols:
                            anon_seq += 1
                        piv_col = _dedup_wide_ident(f"c_{anon_seq}", used_vcols)
                    else:
                        raw_col = k_clean if not k_clean[0].isdigit() else f"{v_col}_{k_clean}"
                        piv_col = _dedup_wide_ident(sanitize_ident(raw_col, "c"), used_vcols)
                    orig_lbl = f"'{escaped_k}'"
                else:
                    raw_col = f"{v_col}_{anon_seq}" if not has_ascii else f"{v_col}_{k_clean}"
                    piv_col = _dedup_wide_ident(sanitize_ident(raw_col, v_col), used_vcols)
                    orig_lbl = f"{v_col}['{escaped_k}']"
                out_vcols.append(piv_col)
                col_map.append((piv_col, orig_lbl))
                select_exprs.append(
                    f"MAX(CASE WHEN {qk} = {lit} THEN {_quote(v_col)} END) AS {_quote(piv_col)}"
                )

        base_vname = sanitize_ident(f"{sql_name}_wide", "table_wide")
        vname = base_vname
        seq = 2
        while vname.lower() in used_names:
            vname = f"{base_vname}_{seq}"
            seq += 1

        vcols_tup = tuple(out_vcols)
        col_map_tup = tuple(col_map)
        cand_info = replace(
            info,
            distinct_keys=tuple(dict.fromkeys(k.strip() for k in full_keys)),
            wide_view_name=vname,
            wide_view_cols=vcols_tup,
            wide_col_map=col_map_tup,
        )
        if not wide_view_fits_schema_budget(
            st, cand_info, tables, eff_packing, schema_max_tokens, full_budget_share=schema_full_budget_share,
        ):
            continue

        used_names.add(vname.lower())
        ddl = (
            f"CREATE TEMP VIEW {_quote(vname)} AS "
            f"SELECT {', '.join(select_exprs)} FROM {qtbl} "
            f"WHERE {qk} IS NOT NULL GROUP BY {ent_grp} ORDER BY MIN(_row)"
        )
        conn.execute(ddl)
        map_pairs = ", ".join(f"{c} = {orig}" for c, orig in col_map_tup)
        desc = f"wide pivot of {sql_name} by {', '.join(info.entity_cols)}: {map_pairs}"
        views_created.append((vname, vcols_tup, desc))
        long_map[sql_name] = cand_info

    return views_created


def _sample_keys_for_note(info: LongTableInfo, question: str) -> tuple[str, str]:
    keys = list(info.distinct_keys)
    q_low = question.lower()
    mentioned = [k for k in keys if k.lower() in q_low]
    example_key = mentioned[0] if mentioned else (keys[-1] if info.kind == "year_rows" else keys[0])

    if len(keys) <= 8:
        return ", ".join(keys), example_key
    if info.kind == "year_rows":
        first_k, last_k = keys[0], keys[-1]
        mid_picks: list[str] = []
        for k in (*mentioned, *keys[1:4]):
            if k not in (first_k, last_k) and k not in mid_picks:
                mid_picks.append(k)
            if len(mid_picks) >= 4:
                break
        mid_picks.sort(key=lambda s: keys.index(s))
        shown_str = ", ".join([first_k, *mid_picks, "...", last_k])
        return shown_str, example_key

    picks = list(dict.fromkeys((*mentioned, *keys)))[:8]
    rem = len(keys) - len(picks)
    return f"{', '.join(picks)}, ... (+{rem} more)", example_key


def format_long_table_note(info: LongTableInfo, question: str = "") -> str:
    """Renders the full-table schema note guiding the model on row-wise years or EAV keys."""
    samples_str, ex_key = _sample_keys_for_note(info, question)
    ex_lit = _sql_key_literal(ex_key, info.key_sql_type)
    wide_sfx = f"; or query wide view {format_wide_view_map(info)}" if info.wide_view_name else ""
    if info.kind == "year_rows":
        return (
            f"years are rows in column {info.key_col} ({samples_str}; do NOT invent year columns) "
            f"-> WHERE {info.key_col} = {ex_lit} (or conditional aggregation / self-join across years){wide_sfx}"
        )
    ent_key = ", ".join((*info.entity_cols, info.key_col))
    val_str = ", ".join(info.value_cols)
    return (
        f"one row per ({ent_key}) with numeric {val_str}: {samples_str} "
        f"-> WHERE {info.key_col} = {ex_lit}, or join the table to itself / aggregate with CASE WHEN{wide_sfx}"
    )


def format_long_table_compact_note(info: LongTableInfo) -> str:
    """Short tag appended to compact `Other tables:` lines for long tables."""
    wide_part = f", wide view {format_wide_view_map(info)}" if info.wide_view_name else ""
    label = "years" if info.kind == "year_rows" else "keys"
    return f"long table: {label} in {info.key_col}{wide_part}"
