"""Deterministic SQL synthesis and execution from D1 Understanding + D3 shape facts (Package D4).

Zero generative model calls during SQL compilation and execution; falls back immediately to the
multi-turn SQL agent whenever any plan mark, binding, schema mapping, or execution invariant is
uncertain.
"""

from __future__ import annotations

import calendar
import functools
from importlib import resources
import json
import math
import re
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from datetime import date as _dt_date
from pathlib import Path
from typing import Protocol

from genai_skopje.answering.lexicon import EQUALS, Lexicon, find_phrases, load_lexicon
from genai_skopje.answering.understanding import EXCLUDE, Filter, Part, Understanding
from genai_skopje.sql.agreement import AgreementRules, choice_agrees
from genai_skopje.sql.binding import (
    AMBIGUOUS,
    BOUND,
    UNKNOWN,
    Binding,
    Candidate,
    Reading,
    _bag,
    _stems,
    bind_understanding,
)
from genai_skopje.sql.engine import SessionTable, SqlResult, SqlSession
from genai_skopje.sql.schema import format_sql_result
from genai_skopje.sql.store import ISO_DATE_UNITS, ColumnMeta, parse_hms_seconds, sanitize_ident


class ManyToOneKeyLike(Protocol):
    column: str
    distinct_count: int
    verified: bool


class TotalRowFactLike(Protocol):
    column: str
    values: Sequence[str]
    group_by: str
    verified_sum: bool
    verified: bool


class TotalColumnFactLike(Protocol):
    column: str
    components: Sequence[str]
    verified_sum: bool
    verified: bool


class GtfsShapeFactsLike(Protocol):
    verified: bool
    calendar_table: str
    calendar_dates_table: str
    range_service_rows: int
    single_day_service_rows: int
    added_exception_rows: int
    removed_exception_rows: int
    active_services_view: str
    active_services_date_col: str
    trips_view: str
    trips_has_route_short_name: bool
    direction_values: Sequence[str]


class TableShapeFactsLike(Protocol):
    table: str
    source_alias: str
    locator_kind: str
    row_count: int
    row_is: str
    verified: bool
    unique_key_cols: Sequence[str]
    key_kind: str
    unique_keys_verified: bool
    many_to_one_keys: Sequence[ManyToOneKeyLike]
    block_values: Sequence[str]
    blocks_verified: bool
    layout: str
    wide_year_groups: Sequence[tuple[str, str, str, str]]
    wide_years_verified: bool
    wide_view_name: str
    helper_views: Sequence[str]
    date_formats: Sequence[Mapping[str, object]]
    split_date_cols: Sequence[Sequence[str]]
    null_markers: Sequence[Mapping[str, object]]
    nullable_active_end_cols: Sequence[Mapping[str, object]]
    total_rows: Sequence[TotalRowFactLike]
    total_columns: Sequence[TotalColumnFactLike]
    units: Sequence[Mapping[str, object]]
    code_domains: Sequence[Mapping[str, object]]
    crs: str
    crs_verified: bool
    bare_projected_geom_cols: Sequence[str]


class ShapeNotesLike(Protocol):
    truncated: bool
    gtfs: Sequence[GtfsShapeFactsLike]
    tables: Sequence[TableShapeFactsLike]


FALLBACK_CORRECTION_MARKS: frozenset[str] = frozenset({
    "period_unread",
    "op_mismatch",
    "polarity_mismatch",
    "depends_added",
    "decimals_unmatched",
})
SAFE_CORRECTION_MARKS: frozenset[str] = frozenset({
    # The program's periods (exp/p4, 29.11.2026): its sure period, the model's pick among its readings, and a part
    # that keeps the model's period as before.
    "period_program",
    "period_picked",
    "period_ambiguous",
    "period_bound",
    "period_iso",
    "value_period",
    "date_iso",
    "number_plain",
    "unit",
})
_BASE_SUPPORTED_OPS: frozenset[str] = frozenset({
    "COUNT",
    "VALUE",
    "SUM",
    "AVG",
    "SHARE",
    "CHANGE",
    "MIN",
    "MAX",
    "COMPARE",
})
_ISO_DAY_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_YEAR_ONLY_RE = re.compile(r"^((?:19|20)\d{2})$")
_WIDE_YR_COL_RE = re.compile(r"^(.+)_((?:19|20)\d{2})$")
_NAME_TOKEN_RE = re.compile(r"[^\W_]+|[%€$£¥‰]")
_PAD_DMY_RE = re.compile(r"^\d{2}/\d{2}/\d{4}$")
_NUM_HEAD_RE = re.compile(r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)(?:\s*(.*))?$")
_PART_REF_RE = re.compile(r"^\(?\s*(?:#|part\s*)?(\d+)\s*\)?$", re.IGNORECASE)
_TRAILING_PAREN_UNIT_RE = re.compile(r"^(.*\S)\s*[(\[{]([^)\]}()\[{]+)[)\]}]\s*$")
_IN_PREP_RE = re.compile(r"(?<!\w)in\s+", re.IGNORECASE)
_PER_WORD_RE = re.compile(r"(?<!\w)per(?!\w)", re.IGNORECASE)
_SLASH_PAIR_RE = re.compile(r"([^\s/()[\]{}.,;:]+)\s*/\s*([^\s/()[\]{}.,;:]+)")
_AMBIG_MILLI_MEGA_LOWS: frozenset[str] = frozenset({"mw", "mwh", "mj"})
_MILLI_MEGA_LOWS: frozenset[str] = frozenset({"ml", "mw", "mwh", "mj"})
_SINGLE_CHAR_RATE_DENOMS: frozenset[str] = frozenset({"s", "h", "d", "a", "m", "g", "L", "l"})
_SINGLE_CHAR_SLASH_LHS_UNITS: dict[str, str] = {
    "m": "m", "g": "g", "t": "t", "J": "J", "W": "W", "L": "L", "l": "L",
}
_SINGLE_CHAR_DENOM_CANON: dict[str, str] = {
    "s": "s", "h": "h", "d": "d", "a": "a", "m": "m", "g": "g", "L": "L", "l": "L",
}
_COL_SINGLE_CHAR_UNITS: dict[str, str] = {
    "m": "m", "g": "g", "t": "t", "s": "s", "h": "h", "d": "d", "a": "a",
    "L": "L", "l": "L", "J": "J", "W": "W",
}
_TIME_UNIT_WORDS: dict[str, str] = {
    "second": "s", "seconds": "s", "sec": "s", "secs": "s",
    "minute": "min", "minutes": "min", "min": "min", "mins": "min",
    "hour": "h", "hours": "h", "hr": "h", "hrs": "h",
    "day": "d", "days": "d",
    "year": "yr", "years": "yr", "yr": "yr", "yrs": "yr",
}
_RATE_DENOM_NOUNS: frozenset[str] = frozenset({
    "capita", "person", "persons", "people", "inhabitant", "inhabitants",
    "resident", "residents", "citizen", "citizens", "household", "households",
    "week", "weeks", "wk", "month", "months", "mo",
})
_SI_FAMILIES: dict[str, tuple[str, float, str]] = {
    "m²": ("area", 1.0, "m²"),
    "m2": ("area", 1.0, "m²"),
    "ha": ("area", 1e4, "ha"),
    "km²": ("area", 1e6, "km²"),
    "km2": ("area", 1e6, "km²"),
    "m": ("length", 1.0, "m"),
    "km": ("length", 1e3, "km"),
    "mWh": ("energy_wh", 1e-3, "mWh"),
    "Wh": ("energy_wh", 1.0, "Wh"),
    "wh": ("energy_wh", 1.0, "Wh"),
    "kWh": ("energy_wh", 1e3, "kWh"),
    "kwh": ("energy_wh", 1e3, "kWh"),
    "MWh": ("energy_wh", 1e6, "MWh"),
    "GWh": ("energy_wh", 1e9, "GWh"),
    "gwh": ("energy_wh", 1e9, "GWh"),
    "TWh": ("energy_wh", 1e12, "TWh"),
    "twh": ("energy_wh", 1e12, "TWh"),
    "mJ": ("energy_j", 1e-3, "mJ"),
    "J": ("energy_j", 1.0, "J"),
    "j": ("energy_j", 1.0, "J"),
    "kJ": ("energy_j", 1e3, "kJ"),
    "kj": ("energy_j", 1e3, "kJ"),
    "MJ": ("energy_j", 1e6, "MJ"),
    "GJ": ("energy_j", 1e9, "GJ"),
    "gj": ("energy_j", 1e9, "GJ"),
    "TJ": ("energy_j", 1e12, "TJ"),
    "tj": ("energy_j", 1e12, "TJ"),
    "g": ("mass", 1.0, "g"),
    "kg": ("mass", 1e3, "kg"),
    "t": ("mass", 1e6, "t"),
    "kt": ("mass", 1e9, "kt"),
    "Mt": ("mass", 1e12, "Mt"),
    "mt": ("mass", 1e12, "Mt"),
    "mW": ("power", 1e-3, "mW"),
    "W": ("power", 1.0, "W"),
    "w": ("power", 1.0, "W"),
    "kW": ("power", 1e3, "kW"),
    "kw": ("power", 1e3, "kW"),
    "MW": ("power", 1e6, "MW"),
    "GW": ("power", 1e9, "GW"),
    "gw": ("power", 1e9, "GW"),
    "mL": ("volume", 1e-3, "mL"),
    "ml": ("volume", 1e-3, "mL"),
    "L": ("volume", 1.0, "L"),
    "l": ("volume", 1.0, "L"),
    "ML": ("volume", 1e6, "ML"),
    "%": ("pct", 1.0, "%"),
}
_SI_LOWER_KEYS: frozenset[str] = frozenset(k.lower() for k in _SI_FAMILIES)
_NEGATED_CMP: dict[str, str] = {
    EQUALS: "!=",
    ">=": "<",
    ">": "<=",
    "<=": ">",
    "<": ">=",
}


@dataclass(frozen=True)
class PlanSqlConfig:
    enabled: bool = True
    answer_only: bool = True
    max_parts: int = 6
    allow_list_op: bool = False
    max_list_rows: int = 25
    # A column chosen in phase 6 that shares no word with words naming no column (choose_links_allow_unshared; the
    # owner's "stay safe", 29.11.2026: off).
    allow_unshared_choice: bool = False


@dataclass(frozen=True)
class CompiledPlan:
    sql: str
    question_type: str
    answer_type: str
    op: str = ""
    decimals: int | None = None
    unit: str = ""
    unit_scale: float = 1.0
    value_scale: str = ""
    compare_op: str = ""
    null_markers: tuple[str, ...] = ()
    pair_units: tuple[str, ...] = ()
    cte_sql: str = field(default="", repr=False, compare=False)
    cte_err: str = field(default="", repr=False, compare=False)


@dataclass(frozen=True)
class ExecutedPlan:
    sql: str
    sql_result: SqlResult
    facts_text: str
    allowed_numbers: tuple[tuple[float, int, bool], ...] = ()
    values: Mapping[str, object] = field(default_factory=dict)


def _sanitize_log_code(raw: str, default: str = "unknown") -> str:
    cleaned = re.sub(r"[^a-z0-9_]+", "_", raw.strip().lower()).strip("_")
    if not cleaned:
        return default
    if not cleaned[0].isalpha():
        cleaned = f"c_{cleaned}"
    return cleaned[:64]


@dataclass(frozen=True)
class D4Outcome:
    used_d4: bool
    answer_type: str
    fallback_reason: str = ""
    plan: CompiledPlan | None = None
    execution: ExecutedPlan | None = None
    # What did not link, for the trace of a dev run (the .19 smoke run, 29.11.2026); never in the run log.
    detail: Mapping[str, object] = field(default_factory=dict)
    # What D4 chose per part it compiled, for the trace of a dev run (to score phases 5 and 6, the owner's decision of
    # 29.11.2026); never in the run log, the plan or the SQL. Each item: {"part": index from 1 or None, "op",
    # "table": sql name or None (the trips table of a GTFS count), "measure_column": or None (the new year's of a
    # wide change), "measure_columns": [old, new] of a wide change or None, "entity_column": or None, "filters":
    # [{"column" (the column queried: the ISO companion or the seconds column of a date, the active-services view's
    # date column of a GTFS date), "comparator", "value" (text, or [start, end] for a period), "polarity", "date":
    # true for a date filter, and "branch": "old" or "new" for the period filter of each branch of a change}]}.
    chosen: tuple[Mapping[str, object], ...] = field(default=(), compare=False, repr=False)

    def to_counters(self) -> dict[str, object]:
        return {
            "d4_evaluated": 1,
            "d4_executed": int(self.used_d4),
            "d4_fallback": int(not self.used_d4),
            "d4_answer_type": self.answer_type,
            "d4_fallback_reason": "" if self.used_d4 else self.fallback_reason,
        }

    def to_run_counters(self) -> dict[str, object]:
        atype = [_sanitize_log_code(self.answer_type)] if self.answer_type else []
        reason = [] if self.used_d4 else [_sanitize_log_code(self.fallback_reason or "unknown")]
        return {
            "d4_evaluated": 1,
            "d4_executed": int(self.used_d4),
            "d4_fallback": int(not self.used_d4),
            "d4_answer_type": atype,
            "d4_fallback_reason": reason,
        }


@dataclass
class D4Stats:
    evaluated: int = 0
    d4_executed: int = 0
    agent_fallback: int = 0
    by_answer_type: dict[str, dict[str, int]] = field(default_factory=dict)
    by_fallback_reason: dict[str, int] = field(default_factory=dict)

    def record(self, outcome: D4Outcome) -> None:
        self.evaluated += 1
        bucket = self.by_answer_type.setdefault(outcome.answer_type, {"d4": 0, "fallback": 0})
        if outcome.used_d4:
            self.d4_executed += 1
            bucket["d4"] += 1
        else:
            self.agent_fallback += 1
            bucket["fallback"] += 1
            reason = outcome.fallback_reason or "unknown"
            self.by_fallback_reason[reason] = self.by_fallback_reason.get(reason, 0) + 1

    def to_dict(self) -> dict[str, object]:
        return {
            "d4_evaluated": self.evaluated,
            "d4_executed": self.d4_executed,
            "d4_fallback": self.agent_fallback,
            "d4_by_answer_type": {k: dict(self.by_answer_type[k]) for k in sorted(self.by_answer_type)},
            "d4_by_fallback_reason": {k: self.by_fallback_reason[k] for k in sorted(self.by_fallback_reason)},
        }

    def format_summary(self) -> str:
        types_s = ", ".join(
            f"{k}:{self.by_answer_type[k]['d4']}/{self.by_answer_type[k]['fallback']}"
            for k in sorted(self.by_answer_type)
        ) or "none"
        reasons_s = ", ".join(
            f"{k}={self.by_fallback_reason[k]}" for k in sorted(self.by_fallback_reason)
        ) or "none"
        return (
            f"D4 summary: d4={self.d4_executed}/{self.evaluated}, fallback={self.agent_fallback}; "
            f"by_type=[{types_s}]; reasons=[{reasons_s}]"
        )


@dataclass(frozen=True)
class _Relation:
    sql_name: str
    columns: tuple[ColumnMeta, ...]
    has_row: bool
    source_alias: str = ""
    source_id: str = ""
    original_file: str = ""
    original_name: str = ""
    sheet_name: str = ""
    title: str = ""
    unit: str = ""
    facts: TableShapeFactsLike | None = None

    def col_map(self) -> dict[str, ColumnMeta]:
        return {c.name.lower(): c for c in self.columns}


@functools.cache
def _default_lexicon() -> Lexicon:
    return load_lexicon()


@dataclass(frozen=True)
class _ShapeLexiconRules:
    aux_original_names: frozenset[str]
    route_role_stems: frozenset[str]
    route_target_cols: frozenset[str]
    trips_stem: str
    routes_stem: str
    trips_table_suffix: str
    trips_original_name: str
    trips_pk: str
    routes_pk: str
    indicator_col_stems: frozenset[str]
    period_col_stems: frozenset[str]
    share_total_stems: frozenset[str]


@functools.cache
def _shape_lexicon_rules() -> _ShapeLexiconRules:
    raw = tomllib.loads(resources.files(__package__).joinpath("shape_lexicon.toml").read_text(encoding="utf-8"))
    gtfs_sec = raw["gtfs"]
    wide_sec = raw["wide_years"]
    return _ShapeLexiconRules(
        aux_original_names=frozenset(str(x).lower() for x in raw["aux_original_names"]),
        route_role_stems=frozenset(s for w in gtfs_sec["route_role_words"] for s in _stems(w)),
        route_target_cols=frozenset(str(c).lower() for c in gtfs_sec["route_target_cols"]),
        trips_stem=str(gtfs_sec["trips_stem"]).lower(),
        routes_stem=str(gtfs_sec["routes_stem"]).lower(),
        trips_table_suffix=str(gtfs_sec["trips_table_suffix"]).lower(),
        trips_original_name=str(gtfs_sec["trips_original_name"]).lower(),
        trips_pk=str(gtfs_sec["trips_pk"]).lower(),
        routes_pk=str(gtfs_sec["routes_pk"]).lower(),
        indicator_col_stems=frozenset(s for w in wide_sec["indicator_col_words"] for s in _stems(w)),
        period_col_stems=frozenset(s for w in wide_sec["period_col_words"] for s in _stems(w)),
        share_total_stems=frozenset(
            s for w in (*raw["total_col_tokens"], *raw["lexical_total_exact"]) for s in _stems(str(w))
        ),
    )


@dataclass(frozen=True)
class _UnitColumnRules:
    exact_names: frozenset[str]
    exclude_names: frozenset[str]
    suffixes: tuple[str, ...]
    known_tokens: frozenset[str]
    pct_tokens: frozenset[str]
    word_aliases: frozenset[str]
    scale_words: frozenset[str] = frozenset()


@functools.cache
def _unit_column_rules() -> _UnitColumnRules:
    raw = tomllib.loads(resources.files(__package__).joinpath("shape_lexicon.toml").read_text(encoding="utf-8"))
    usec = raw["unit_columns"]
    aliases_low = frozenset(str(k).lower() for k in usec["unit_aliases"])
    return _UnitColumnRules(
        exact_names=frozenset(str(x).lower() for x in usec["exact_names"]),
        exclude_names=frozenset(str(x).lower() for x in usec["exclude_names"]),
        suffixes=tuple(str(s).lower() for s in usec["suffixes"]),
        known_tokens=frozenset(str(x).lower() for x in usec["known_unit_tokens"]),
        pct_tokens=frozenset(str(x).lower() for x in usec["pct_tokens"]),
        word_aliases=aliases_low,
        scale_words=frozenset(str(x).lower() for x in usec["scale_words"]),
    )


@functools.cache
def _unit_canon_map() -> dict[str, str]:
    raw = tomllib.loads(resources.files(__package__).joinpath("shape_lexicon.toml").read_text(encoding="utf-8"))
    usec = raw["unit_columns"]
    rules = _unit_column_rules()
    canon_by_low: dict[str, str] = {
        t: (t.upper() if len(t) == 3 and t.isalpha() else t)
        for t in (rules.known_tokens - rules.pct_tokens - _SI_LOWER_KEYS - {"in"})
    }
    canon_by_low.update(_default_lexicon().units)
    canon_by_low.update({str(k).lower(): str(v) for k, v in usec["unit_aliases"].items()})
    return canon_by_low


def _is_verified_attr(obj: object, attr: str = "verified") -> bool:
    return getattr(obj, attr, False) is True


def _is_verified_map(d: Mapping[str, object]) -> bool:
    return d.get("verified", False) is True


def _is_verified_total_row(tr: TotalRowFactLike) -> bool:
    return _is_verified_attr(tr) and getattr(tr, "verified_sum", False) is True


def _is_verified_total_col(tc: TotalColumnFactLike) -> bool:
    return _is_verified_attr(tc) and getattr(tc, "verified_sum", False) is True


def quote_ident(name: str) -> str:
    """Quotes a SQLite identifier safely with doubled internal double-quotes."""
    if not name or "\x00" in name:
        raise ValueError("SQL identifier must be non-empty without NUL bytes.")
    return '"' + name.replace('"', '""') + '"'


def quote_literal(value: str) -> str:
    """Quotes a SQLite string literal safely with doubled internal single-quotes."""
    return "'" + value.replace("'", "''") + "'"


def classify_correction_marks(marks: Sequence[str]) -> str | None:
    """Returns `None` when all marks are safe conversions, else the fallback reason (fail-closed on unknown)."""
    for mark in marks:
        if mark not in SAFE_CORRECTION_MARKS and mark not in FALLBACK_CORRECTION_MARKS:
            return "unknown_correction_mark"
    for mark in marks:
        if mark in FALLBACK_CORRECTION_MARKS:
            return mark
    return None


def classify_question_type(reading: Understanding | None) -> str:
    """Normalizes `reading` into a telemetry question category (`count`, `scalar`, `yes_no`, `which`, `pair`, ...)."""
    if reading is None or not reading.parts:
        return "unknown"
    parts = reading.parts
    last_op = parts[-1].op
    atype = reading.answer_type
    if last_op == "COMPARE" or atype == "yes_no":
        return "yes_no"
    if any(p.op == "LIST" for p in parts) or atype == "list":
        return "list"
    if last_op == "CHANGE":
        return "change"
    if len(parts) >= 2 and all(not p.depends_on for p in parts):
        return "pair"
    if last_op == "SHARE":
        return "scalar"
    if len(parts) == 1 and last_op in ("MIN", "MAX") and atype == "text":
        return "which"
    if last_op == "COUNT" or (last_op == "VALUE" and atype == "count"):
        return "count"
    if last_op in _BASE_SUPPORTED_OPS or atype in ("decimal", "percentage", "date", "text", "count"):
        return "scalar"
    return "unknown"


def _topological_part_order(parts: Sequence[Part]) -> tuple[str | None, tuple[int, ...]]:
    n = len(parts)
    for idx, part in enumerate(parts, start=1):
        for dep in part.depends_on:
            if dep < 1 or dep > n or dep == idx:
                return "invalid_depends_on", ()
    dependents: dict[int, list[int]] = {i: [] for i in range(1, n + 1)}
    in_deg: dict[int, int] = {}
    for idx, part in enumerate(parts, start=1):
        uniq_deps = tuple(dict.fromkeys(part.depends_on))
        in_deg[idx] = len(uniq_deps)
        for dep in uniq_deps:
            dependents[dep].append(idx)
    ready = [i for i in range(1, n + 1) if in_deg[i] == 0]
    order: list[int] = []
    pos = 0
    while pos < len(ready):
        cur = ready[pos]
        pos += 1
        order.append(cur)
        for nxt in dependents[cur]:
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                ready.append(nxt)
    if len(order) != n:
        return "depends_cycle", ()
    return None, tuple(order)


def _is_stem_subset_value_bound(
    flt: Filter,
    b: Binding,
    rel_columns: Sequence[ColumnMeta] | None = None,
) -> bool:
    if b.value_status != BOUND or len(b.values) != 1:
        return False
    f_stems = set(_stems(flt.column))
    cand_col = b.values[0].column
    if not f_stems or not (f_stems <= set(_stems(cand_col))):
        return False
    if rel_columns is None:
        return True
    matched = [
        c for c in rel_columns
        if c.name != "_row" and f_stems <= (set(_stems(c.name)) | set(_stems(c.original)))
    ]
    return len(matched) == 1 and matched[0].name.lower() == cand_col.lower()


def _can_resolve_unknown_column(
    flt: Filter,
    binding: Binding,
    shape: ShapeNotesLike | None,
) -> bool:
    if (
        (binding.value_status == BOUND and len(binding.values) == 1 and binding.values[0].column == "_block")
        or _is_stem_subset_value_bound(flt, binding)
    ):
        return True
    if shape is None:
        return False
    if shape.gtfs and (flt.period is not None or bool(flt.value)):
        return True
    return any(bool(tf.wide_year_groups) or len(tf.block_values) >= 2 for tf in shape.tables)


def check_plan_eligibility(
    reading: Understanding | None,
    bindings: Sequence[Binding] = (),
    marks: Sequence[str] = (),
    *,
    shape: ShapeNotesLike | None = None,
    cfg: PlanSqlConfig = PlanSqlConfig(),
) -> str | None:
    """Returns `None` if `(reading, bindings, marks)` passes Step 1 eligibility guards, else the fallback reason."""
    if not cfg.enabled:
        return "disabled"
    if reading is None:
        return "no_understanding"
    mark_err = classify_correction_marks(marks)
    if mark_err is not None:
        return mark_err
    if not reading.parts:
        return "empty_parts"
    if len(reading.parts) > cfg.max_parts:
        return "too_many_parts"
    dep_err, _ = _topological_part_order(reading.parts)
    if dep_err is not None:
        return dep_err

    allowed_ops = _BASE_SUPPORTED_OPS | ({"LIST"} if cfg.allow_list_op else set())
    for part in reading.parts:
        if part.notes:
            return "part_notes"
        if part.op == "LIST" and not cfg.allow_list_op:
            return "unsupported_op_list"
        if part.op not in allowed_ops:
            return "unsupported_op"
        if part.op == "COMPARE" and part.compare is None:
            return "missing_compare"

    by_pf: dict[tuple[int, int], Binding] = {}
    for item in bindings:
        key = (item.part, item.filter)
        if key in by_pf:
            return "duplicate_binding"
        by_pf[key] = item

    for p_idx, part in enumerate(reading.parts, start=1):
        for f_idx, flt in enumerate(part.filters, start=1):
            b = by_pf.get((p_idx, f_idx))
            if b is None:
                return "missing_binding"
            if b.value_status not in ("", BOUND):
                return f"value_{b.value_status}"
            if b.column_status == AMBIGUOUS:
                return "column_ambiguous"
            if b.value_status == BOUND and len(b.values) != 1:
                return "value_ambiguous"
            if b.column_status == BOUND and b.value_status == BOUND:
                rd0, val0 = b.readings[0], b.values[0]
                if (rd0.table.lower(), rd0.column.lower()) != (val0.table.lower(), val0.column.lower()):
                    return "binding_column_value_mismatch"
            if b.column_status == UNKNOWN and not _can_resolve_unknown_column(flt, b, shape):
                return "column_unknown"
    return None


def _build_relations(session: SqlSession, shape: ShapeNotesLike | None) -> dict[str, _Relation]:
    facts_by_tbl = {tf.table.lower(): tf for tf in (shape.tables if shape is not None else ())}
    aux_names = _shape_lexicon_rules().aux_original_names
    out: dict[str, _Relation] = {}
    base_by_low: dict[str, SessionTable] = {}
    for st in session.tables:
        if st.meta.original_name.lower() in aux_names:
            continue
        low = st.sql_name.lower()
        base_by_low[low] = st
        out[low] = _Relation(
            sql_name=st.sql_name,
            columns=st.meta.columns,
            has_row=any(c.name == "_row" for c in st.meta.columns),
            source_alias=st.source_alias,
            source_id=st.source_id,
            original_file=st.original_file,
            original_name=st.meta.original_name,
            sheet_name=st.meta.sheet_name,
            title=st.meta.title,
            unit=st.meta.unit,
            facts=facts_by_tbl.get(low),
        )
    for v_name, v_cols, _ in session.helper_views:
        v_low = v_name.lower()
        base_st = base_by_low.get(v_low.removesuffix("_wide"))
        base_cols = {c.name.lower(): c for c in base_st.meta.columns} if base_st is not None else {}
        default_val_type = "REAL" if base_st is not None else "TEXT"
        cols_meta = tuple(base_cols.get(cn.lower(), ColumnMeta(cn, default_val_type, cn)) for cn in v_cols)
        out[v_low] = _Relation(
            sql_name=v_name,
            columns=cols_meta,
            has_row="_row" in v_cols,
            source_alias=base_st.source_alias if base_st is not None else "",
            source_id=base_st.source_id if base_st is not None else "",
            original_file=base_st.original_file if base_st is not None else "",
            facts=facts_by_tbl.get(v_low),
        )
    return out


def _resolve_unit_key(raw: str) -> str:
    s = " ".join(raw.strip().split())
    if s in _SI_FAMILIES:
        return _SI_FAMILIES[s][2]
    low = s.lower()
    if low in _SI_FAMILIES:
        return _SI_FAMILIES[low][2]
    return _unit_canon_map().get(low, s)


def _match_prose_unit(raw_cand: str, lexicon: Lexicon) -> str:
    cand = " ".join(raw_cand.strip().split())
    low = cand.lower()
    if not cand or (len(cand) == 1 and cand.isalpha()) or cand in _AMBIG_MILLI_MEGA_LOWS:
        return ""
    if cand in _SI_FAMILIES:
        return _SI_FAMILIES[cand][2]
    if low in _SI_LOWER_KEYS:
        return ""
    if low in lexicon.units:
        return lexicon.units[low]
    rules = _unit_column_rules()
    canon_map = _unit_canon_map()
    if low in rules.word_aliases:
        return canon_map[low]
    if low in canon_map:
        disp = canon_map[low]
        return disp if cand in (low, disp) else ""
    return ""


def _milli_mega_by_low(text: str) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for tok in re.findall(r"[A-Za-z]+", text):
        low = tok.lower()
        if low in _MILLI_MEGA_LOWS:
            out.setdefault(low, set()).add(tok)
    return out


def _same_milli_mega_case(a: str, b: str) -> bool:
    ma = _milli_mega_by_low(a)
    mb = _milli_mega_by_low(b)
    return all(ma[k] == mb[k] for k in (ma.keys() & mb.keys()))


def _col_milli_mega_compatible(probe: str, col: ColumnMeta) -> bool:
    ref = col.original if _milli_mega_by_low(col.original) else col.name
    return _same_milli_mega_case(probe, ref)


def _raw_matches_col_exact(raw_meas: str, col: ColumnMeta) -> bool:
    s = raw_meas.strip()
    return (
        s.lower() in (col.name.lower(), col.original.strip().lower())
        and _col_milli_mega_compatible(s, col)
    )


def _prose_segment_unit(tok: str, lexicon: Lexicon) -> str:
    u_pr = _match_prose_unit(tok, lexicon)
    if u_pr:
        return u_pr
    low = tok.lower()
    return _TIME_UNIT_WORDS[low] if (not tok.isupper() and low in _TIME_UNIT_WORDS) else ""


def _slash_token_unit(tok: str, lexicon: Lexicon) -> str:
    if len(tok) == 1:
        return _SINGLE_CHAR_SLASH_LHS_UNITS.get(tok, "")
    return _prose_segment_unit(tok, lexicon)


def _parse_rate_slash_pair(raw_lhs: str, raw_rhs: str, lexicon: Lexicon) -> tuple[str, str] | None:
    lhs, rhs = raw_lhs, raw_rhs
    lhs_u = _slash_token_unit(lhs, lexicon)
    if len(rhs) == 1:
        if rhs not in _SINGLE_CHAR_RATE_DENOMS or (len(lhs) == 1 and lhs.isupper() and rhs.isupper()):
            return None
        rhs_canon = f"unit:{_SINGLE_CHAR_DENOM_CANON[rhs]}"
        if lhs_u:
            return f"unit:{lhs_u}", rhs_canon
        if len(lhs) >= 3 and lhs.isalpha() and not lhs.isupper():
            return lhs, rhs_canon
        return None
    if rhs.lower() == "in" and not lhs_u:
        return None
    rhs_u = _slash_token_unit(rhs, lexicon)
    if rhs_u:
        return (f"unit:{lhs_u}" if lhs_u else lhs), f"unit:{rhs_u}"
    if not rhs.isupper() and rhs.lower() in _RATE_DENOM_NOUNS:
        return (f"unit:{lhs_u}" if lhs_u else lhs), rhs
    return None


def _is_rate_phrase(text: str, lexicon: Lexicon | None = None) -> bool:
    eff_lex = lexicon if lexicon is not None else _default_lexicon()
    norm = text.replace("_", " ")
    if _PER_WORD_RE.search(norm) is not None:
        return True
    return any(
        _parse_rate_slash_pair(m.group(1), m.group(2), eff_lex) is not None
        for m in _SLASH_PAIR_RE.finditer(norm)
    )


def _canonical_rate_signature(
    text: str,
    lexicon: Lexicon | None = None,
    *,
    is_column: bool = False,
) -> tuple[frozenset[str], ...] | None:
    eff_lex = lexicon if lexicon is not None else _default_lexicon()
    work = text.replace("_", " ")
    slash_repls = [
        (m.start(), m.end(), parsed)
        for m in _SLASH_PAIR_RE.finditer(work)
        if (parsed := _parse_rate_slash_pair(m.group(1), m.group(2), eff_lex)) is not None
    ]
    w_chars = list(work)
    for s_i, e_i, (l_rep, r_rep) in reversed(slash_repls):
        w_chars[s_i:e_i] = list(f" {l_rep} per {r_rep} ")
    work_norm = "".join(w_chars).replace("/", " ")
    raw_segs = _PER_WORD_RE.split(work_norm)
    if len(raw_segs) < 2:
        return None
    seg_out: list[frozenset[str]] = []
    for seg in raw_segs:
        s_chars = list(seg)
        u_repls = [
            (s_i, e_i, name)
            for tbl, name, s_i, e_i in find_phrases(eff_lex, seg)
            if tbl == "units" and (is_column or bool(_match_prose_unit(seg[s_i:e_i], eff_lex)))
        ]
        for s_i, e_i, u_name in reversed(u_repls):
            s_chars[s_i:e_i] = list(f" unit:{u_name} ")
        cleaned_seg = re.sub(r"[()[\]{}.,;]+", " ", "".join(s_chars))
        seg_tokens: set[str] = set()
        for tok in cleaned_seg.split():
            if tok.startswith("unit:"):
                seg_tokens.add(tok)
                continue
            u_seg = (
                _COL_SINGLE_CHAR_UNITS.get(tok, "")
                if (is_column and len(tok) == 1)
                else _prose_segment_unit(tok, eff_lex)
            )
            if u_seg:
                seg_tokens.add(f"unit:{u_seg}")
            else:
                seg_tokens.update(_stems(tok))
        if not seg_tokens:
            return None
        seg_out.append(frozenset(seg_tokens))
    return tuple(seg_out)


def _clean_measure_and_unit(
    text: str, lexicon: Lexicon, *, part_unit: str = "",
) -> tuple[str, str, bool, bool]:
    """Extracts `(cleaned_measure_text, requested_unit, has_sum_phrase, is_pure_sum)` from D1 `Part` only."""
    p_u = part_unit.strip()
    req_unit = _resolve_unit_key(p_u) if p_u else ""
    work_text = text
    is_rate_text = _is_rate_phrase(text, lexicon)
    matched_trailing = is_rate_text

    if not matched_trailing:
        pm = _TRAILING_PAREN_UNIT_RE.match(text)
        if pm is not None:
            inner_cand = re.sub(r"^in\s+", "", pm.group(2).strip(), flags=re.IGNORECASE)
            u_tr = _match_prose_unit(inner_cand, lexicon)
            if u_tr:
                work_text = pm.group(1)
                if not req_unit:
                    req_unit = u_tr
                matched_trailing = True

    if not matched_trailing:
        in_matches = list(_IN_PREP_RE.finditer(text))
        if in_matches:
            last_in = in_matches[-1]
            head = text[:last_in.start()]
            tail_cand = text[last_in.end():].strip().strip("()[]{}").strip()
            has_valid_head = bool(head.strip()) and not head.rstrip().endswith(("(", "[", "{"))
            u_tr = _match_prose_unit(tail_cand, lexicon) if has_valid_head else ""
            if u_tr:
                work_text = head
                if not req_unit:
                    req_unit = u_tr
                matched_trailing = True

    spans = find_phrases(lexicon, work_text)
    has_sum = any(tbl == "ops" and name == "SUM" for tbl, name, _, _ in spans)
    blank_idxs: set[int] = set()
    if not matched_trailing:
        unit_spans = [
            (idx, name)
            for idx, (tbl, name, s_i, e_i) in enumerate(spans)
            if tbl == "units" and bool(_match_prose_unit(work_text[s_i:e_i], lexicon))
        ]
        if unit_spans:
            u_idx, u_name = unit_spans[-1]
            if not req_unit:
                req_unit = u_name
            blank_idxs.add(u_idx)
            if (
                u_idx > 0
                and spans[u_idx - 1][:2] == ("periods", "within")
                and work_text[spans[u_idx - 1][2]:spans[u_idx - 1][3]].lower() == "in"
                and not work_text[spans[u_idx - 1][3]:spans[u_idx][2]].strip()
            ):
                blank_idxs.add(u_idx - 1)

    chars = list(work_text)
    for idx, (tbl, name, start, end) in enumerate(spans):
        if tbl in ("ops", "roles") or (tbl == "periods" and name == "joining") or idx in blank_idxs:
            for pos in range(start, end):
                chars[pos] = " "
    cleaned = " ".join("".join(chars).split())
    is_pure_sum = has_sum and not cleaned
    return cleaned or work_text.strip() or text, req_unit, has_sum, is_pure_sum


def _unit_conversion(col_unit: str, req_unit: str) -> tuple[float, str] | None:
    c_key = _resolve_unit_key(col_unit)
    r_key = _resolve_unit_key(req_unit)
    if c_key == r_key or (c_key not in _SI_FAMILIES and r_key not in _SI_FAMILIES and c_key.lower() == r_key.lower()):
        return 1.0, r_key
    if c_key in _SI_FAMILIES and r_key in _SI_FAMILIES:
        fam_c, mul_c, _ = _SI_FAMILIES[c_key]
        fam_r, mul_r, disp_r = _SI_FAMILIES[r_key]
        if fam_c == fam_r:
            return mul_c / mul_r, disp_r
    return None


def _reconcile_binary_units(u_a: str, u_b: str) -> tuple[float, float, str, str]:
    """Reconciles units `(u_a, u_b)` into `(scale_a, scale_b, common_unit, error_reason)`."""
    if not u_a and not u_b:
        return 1.0, 1.0, "", ""
    if bool(u_a) != bool(u_b):
        return 1.0, 1.0, "", "incompatible_units"
    ka, kb = _resolve_unit_key(u_a), _resolve_unit_key(u_b)
    if ka == kb or (ka not in _SI_FAMILIES and kb not in _SI_FAMILIES and ka.lower() == kb.lower()):
        return 1.0, 1.0, kb, ""
    if ka in _SI_FAMILIES and kb in _SI_FAMILIES:
        fam_a, mul_a, disp_a = _SI_FAMILIES[ka]
        fam_b, mul_b, disp_b = _SI_FAMILIES[kb]
        if fam_a == fam_b:
            if mul_a >= mul_b:
                return mul_a / mul_b, 1.0, disp_b, ""
            return 1.0, mul_b / mul_a, disp_a, ""
    return 1.0, 1.0, "", "incompatible_units"


def _format_num_sql(val: float) -> str:
    return str(int(val)) if val.is_integer() else repr(val)


def _parse_numeric_filter_value(
    raw: str,
    col_unit: str,
    lexicon: Lexicon,
    *,
    require_unit_if_nonzero: bool = False,
) -> tuple[str | None, str]:
    m = _NUM_HEAD_RE.fullmatch(raw.strip())
    if m is None or not math.isfinite(float(m.group(1))):
        return None, "non_numeric_filter_value"
    num_val = float(m.group(1))
    tail = (m.group(2) or "").strip()
    if not tail:
        if require_unit_if_nonzero and col_unit and abs(num_val) > 1e-15:
            return None, "incompatible_units"
        return _format_num_sql(num_val), ""
    val_unit = _match_prose_unit(tail, lexicon)
    if not val_unit:
        return None, "non_numeric_filter_value"
    if not col_unit:
        return None, ("incompatible_units" if require_unit_if_nonzero else "unit_mismatch")
    conv = _unit_conversion(val_unit, col_unit)
    if conv is None:
        return None, ("incompatible_units" if require_unit_if_nonzero else "unit_mismatch")
    scaled = num_val * conv[0]
    if not math.isfinite(scaled):
        return None, "numeric_overflow"
    return _format_num_sql(scaled), ""


def _parse_iso_day(text: str) -> tuple[int, int, int] | None:
    m = _ISO_DAY_RE.fullmatch(text.strip())
    if m is None:
        return None
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    try:
        _dt_date(y, mo, d)
    except ValueError:
        return None
    return y, mo, d


def _compile_cmp_sql(expr: str, cmp_op: str, polarity: str, lit_a: str, lit_b: str = "") -> str:
    neg = polarity == EXCLUDE
    if lit_b:
        kw = "NOT BETWEEN" if neg else "BETWEEN"
        return f"{expr} {kw} {lit_a} AND {lit_b}"
    eff_op = _NEGATED_CMP[cmp_op] if neg else cmp_op
    return f"{expr} {eff_op} {lit_a}"


def _wrap_text_date_guards(
    target_expr: str,
    glob_pat: str,
    null_markers: Sequence[str],
    core_sql: str,
    *,
    exact_pin: bool,
    always_guard: bool = False,
    trim_glob: bool = False,
) -> str:
    if exact_pin and not always_guard:
        return core_sql
    t_expr = f"TRIM({target_expr})"
    glob_lhs = t_expr if trim_glob else target_expr
    guards = [f"{t_expr} != ''", f"{glob_lhs} GLOB {quote_literal(glob_pat)}"]
    if len(null_markers) == 1:
        guards.append(f"{t_expr} != {quote_literal(null_markers[0])}")
    elif len(null_markers) > 1:
        guards.append(f"{t_expr} NOT IN ({', '.join(quote_literal(m) for m in null_markers)})")
    return " AND ".join([*guards, core_sql])


def _compile_date_predicate(
    col: ColumnMeta,
    df: Mapping[str, object] | None,
    flt: Filter,
    col_map: Mapping[str, ColumnMeta],
    *,
    null_markers: Sequence[str] = (),
) -> tuple[str | None, str, bool]:
    """Returns `(sql_predicate, error_reason, is_exact_single_day)`."""
    if df is None:
        return None, "unverified_date_format", False
    raw_pat = str(df.get("pattern") or "")
    if raw_pat == "AMBIGUOUS_SLASH":
        return None, "ambiguous_date_order", False
    if raw_pat == "DMY_DATETIME":
        return None, "unsupported_date_format", False
    if not _is_verified_map(df) or df.get("all_match", False) is not True or raw_pat == "MIXED":
        return None, "unverified_date_format", False

    iso_col_name = str(df.get("iso_column") or "")
    via_iso = False
    is_companion_iso = col.unit in ISO_DATE_UNITS or (
        bool(iso_col_name) and iso_col_name.lower() == col.name.lower()
    )
    if is_companion_iso:
        target_col, pattern, sql_type, via_iso = col.name, "ISO_DATE", "TEXT", True
    elif iso_col_name and iso_col_name.lower() in col_map:
        target_col, pattern, sql_type, via_iso = col_map[iso_col_name.lower()].name, "ISO_DATE", "TEXT", True
    else:
        target_col = col.name
        pattern = raw_pat
        sql_type = str(df.get("sql_type") or col.sql_type)
    _note_queried(target_col)

    if (
        not via_iso
        and sql_type == "TEXT"
        and pattern in ("ISO_DATE", "INT_YYYYMMDD", "ISO_TIMESTAMP")
        and df.get("lexical_order_safe") is False
    ):
        return None, "unverified_date_format", False

    target_expr = quote_ident(target_col)
    if pattern == "DMY_SLASH_PAD":
        sample_s = str(df.get("sample") or "")
        if df.get("has_unpad") or (sample_s and not _PAD_DMY_RE.fullmatch(sample_s)):
            return None, "unverified_date_format", False

    if pattern in ("GTFS_OVER_24H_TIME", "HMS_TIME"):
        if flt.comparator == "between" and flt.period is None:
            return None, "missing_between_bounds", False
        sec_col = str(df.get("sec_column") or "")
        secs = parse_hms_seconds(flt.value.strip()) if (sec_col and flt.period is None) else None
        if secs is not None and sec_col.lower() in col_map:
            s_expr = quote_ident(col_map[sec_col.lower()].name)
            _note_queried(col_map[sec_col.lower()].name)
            return (
                _compile_cmp_sql(s_expr, flt.comparator, flt.polarity, str(secs)),
                "",
                flt.comparator == EQUALS and flt.polarity != EXCLUDE,
            )
        return None, "unsupported_date_format", False

    if flt.period is not None:
        s_raw, e_raw = flt.period.start.strip(), flt.period.end.strip()
        if s_raw and e_raw:
            d_start = _parse_iso_day(s_raw)
            d_end = _parse_iso_day(e_raw)
            if d_start is None or d_end is None:
                return None, "unparsed_date_filter", False
            if d_start > d_end:
                return None, "invalid_date_range", False
            if d_start < d_end and flt.comparator not in (EQUALS, "between"):
                return None, "ambiguous_period_comparator", False
            same_day = d_start == d_end and flt.comparator != "between"
        elif (s_raw and not e_raw and flt.comparator in (">=", ">")) or (
            e_raw and not s_raw and flt.comparator in ("<=", "<")
        ):
            d_one = _parse_iso_day(s_raw or e_raw)
            if d_one is None:
                return None, "unparsed_date_filter", False
            d_start = d_end = d_one
            same_day = True
        else:
            return None, "unparsed_date_filter", False
    elif (yr_m := _YEAR_ONLY_RE.fullmatch(flt.value.strip())) is not None and flt.comparator in (EQUALS, "between"):
        yr = int(yr_m.group(1))
        d_start, d_end, same_day = (yr, 1, 1), (yr, 12, 31), False
    else:
        if flt.comparator == "between":
            return None, "missing_between_bounds", False
        d_one = _parse_iso_day(flt.value)
        if d_one is None:
            return None, "unparsed_date_filter", False
        d_start = d_end = d_one
        same_day = True

    s_iso = f"{d_start[0]:04d}-{d_start[1]:02d}-{d_start[2]:02d}"
    e_iso = f"{d_end[0]:04d}-{d_end[1]:02d}-{d_end[2]:02d}"
    exact_pin = same_day and flt.comparator == EQUALS and flt.polarity != EXCLUDE

    if pattern == "DMY_SLASH_NO_PAD":
        neg = flt.polarity == EXCLUDE
        dmy_glob = "[1-9]*/[1-9]*/[0-9][0-9][0-9][0-9]"
        t_trim = f"TRIM({target_expr})"
        if same_day and flt.comparator == EQUALS:
            op_s = "!=" if neg else "="
            core = f"{t_trim} {op_s} {quote_literal(f'{d_start[2]}/{d_start[1]}/{d_start[0]}')}"
            return (
                _wrap_text_date_guards(target_expr, dmy_glob, null_markers, core, exact_pin=exact_pin, trim_glob=True),
                "",
                exact_pin,
            )
        if not same_day and flt.comparator in (EQUALS, "between"):
            last_dom = calendar.monthrange(d_start[0], d_start[1])[1]
            kw = "NOT LIKE" if neg else "LIKE"
            if d_start[0] == d_end[0] and d_start[1] == d_end[1] and d_start[2] == 1 and d_end[2] == last_dom:
                core = f"{t_trim} {kw} {quote_literal(f'%/{d_start[1]}/{d_start[0]}')}"
                return (
                    _wrap_text_date_guards(target_expr, dmy_glob, null_markers, core, exact_pin=False, trim_glob=True),
                    "",
                    False,
                )
            if d_start[0] == d_end[0] and (d_start[1], d_start[2]) == (1, 1) and (d_end[1], d_end[2]) == (12, 31):
                core = f"{t_trim} {kw} {quote_literal(f'%/{d_start[0]}')}"
                return (
                    _wrap_text_date_guards(target_expr, dmy_glob, null_markers, core, exact_pin=False, trim_glob=True),
                    "",
                    False,
                )
        return None, "unsupported_date_range_no_iso", False

    date_glob = ""
    always_guard = False
    trim_glob = False
    if pattern == "ISO_DATE":
        date_glob = "[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]"
        cmp_expr, lit_s, lit_e = target_expr, quote_literal(s_iso), quote_literal(e_iso)
    elif pattern == "ISO_TIMESTAMP":
        date_glob = "[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]*"
        always_guard = True
        cmp_expr = f"substr({target_expr}, 1, 10)"
        lit_s, lit_e = quote_literal(s_iso), quote_literal(e_iso)
    elif pattern == "INT_YYYYMMDD":
        date_glob = "[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]"
        s_ymd = f"{d_start[0]:04d}{d_start[1]:02d}{d_start[2]:02d}"
        e_ymd = f"{d_end[0]:04d}{d_end[1]:02d}{d_end[2]:02d}"
        cmp_expr = target_expr
        lit_s = str(int(s_ymd)) if sql_type == "INTEGER" else quote_literal(s_ymd)
        lit_e = str(int(e_ymd)) if sql_type == "INTEGER" else quote_literal(e_ymd)
    elif pattern == "DMY_SLASH_PAD":
        date_glob = "[0-9][0-9]/[0-9][0-9]/[0-9][0-9][0-9][0-9]"
        always_guard = True
        trim_glob = True
        t_trim = f"TRIM({target_expr})"
        cmp_expr = (
            f"(substr({t_trim}, 7, 4) || '-' || substr({t_trim}, 4, 2) "
            f"|| '-' || substr({t_trim}, 1, 2))"
        )
        lit_s, lit_e = quote_literal(s_iso), quote_literal(e_iso)
    else:
        return None, "unsupported_date_format", False

    core_cmp = (
        _compile_cmp_sql(cmp_expr, flt.comparator, flt.polarity, lit_s)
        if same_day
        else _compile_cmp_sql(cmp_expr, "between", flt.polarity, lit_s, lit_e)
    )
    if sql_type == "TEXT":
        core_cmp = _wrap_text_date_guards(
            target_expr, date_glob, null_markers, core_cmp,
            exact_pin=exact_pin, always_guard=always_guard, trim_glob=trim_glob,
        )
    return core_cmp, "", (exact_pin if same_day else False)


def _check_table_facts_for_name(tbl_low: str, shape: ShapeNotesLike) -> str:
    tf_map = {tf.table.lower(): tf for tf in shape.tables}
    tf = tf_map.get(tbl_low)
    if tf is None:
        return "truncated_shape_facts" if bool(getattr(shape, "truncated", False)) else "missing_table_shape_facts"
    return "" if _is_verified_attr(tf) else "unverified_table_facts"


def _gtfs_allows_unbound_value_col(
    flt: Filter,
    rd_tbl: str,
    rd_col: str,
    session: SqlSession,
    trips_st: SessionTable,
    routes_st: SessionTable | None,
) -> bool:
    f_stems = set(_stems(flt.column))
    sub_hits = [
        (st.sql_name.lower(), c.name.lower())
        for st in session.tables
        for c in st.meta.columns
        if c.name != "_row" and bool(f_stems) and f_stems <= (set(_stems(c.name)) | set(_stems(c.original)))
    ]
    if sub_hits == [(rd_tbl, rd_col)]:
        return True
    srules = _shape_lexicon_rules()
    role_stems, route_cols = srules.route_role_stems, srules.route_target_cols
    if (
        routes_st is None
        or rd_tbl != routes_st.sql_name.lower()
        or rd_col not in route_cols
        or not (f_stems & role_stems)
    ):
        return False
    tr_low, rt_low = trips_st.sql_name.lower(), routes_st.sql_name.lower()
    other_stems = {
        s
        for st in session.tables
        if st.sql_name.lower() != rt_low
        for s in (
            *_stems(st.sql_name),
            *_stems(st.meta.original_name),
            *(
                cs for c in st.meta.columns
                if c.name != "_row" and not (st.sql_name.lower() == tr_low and c.name.lower() == "route_id")
                for cs in (*_stems(c.name), *_stems(c.original))
            ),
        )
    }
    return not bool(f_stems & other_stems)


def _check_gtfs_table_grain_and_rows(
    tbl_st: SessionTable,
    alias: str,
    req_pk: str,
    eq_pinned: set[str],
    shape: ShapeNotesLike,
) -> tuple[list[str], str]:
    tbl_low = tbl_st.sql_name.lower()
    tf_err = _check_table_facts_for_name(tbl_low, shape)
    if tf_err:
        return [], tf_err
    tf = next(t for t in shape.tables if t.table.lower() == tbl_low)
    has_blk_col = any(c.name == "_block" for c in tbl_st.meta.columns)
    if has_blk_col or bool(tf.block_values):
        if not _is_verified_attr(tf, "blocks_verified"):
            return [], "unverified_blocks"
        if len(tf.block_values) >= 2 and "_block" not in eq_pinned:
            return [], "ambiguous_block"
    if (
        not _is_verified_attr(tf, "unique_keys_verified")
        or tuple(k.lower() for k in tf.unique_key_cols) != (req_pk,)
    ):
        return [], "unverified_grain"
    tr_err = _check_unpinned_total_rows(tf, eq_pinned)
    if tr_err:
        return [], tr_err
    return _exclude_total_rows_clauses(tf, eq_pinned, qual=alias), ""


def _try_compile_gtfs_count(
    part: Part,
    part_bindings: Sequence[Binding],
    session: SqlSession,
    shape: ShapeNotesLike,
    lexicon: Lexicon,
) -> tuple[str | None, str]:
    if len(shape.gtfs) != 1:
        return None, "ambiguous_gtfs_feed"
    gfact = shape.gtfs[0]
    srules = _shape_lexicon_rules()
    by_stem = {st.meta.name.lower(): st for st in session.tables}
    trips_st = by_stem.get(srules.trips_stem)
    routes_st = by_stem.get(srules.routes_stem)
    ent_stems = set(_stems(part.entity))
    meas_stems = set(_stems(part.measure))
    tr_name_stems = set(_stems(trips_st.sql_name)) if trips_st is not None else set()
    if trips_st is None or not (tr_name_stems & (ent_stems | meas_stems)):
        return None, "non_gtfs_trip_query"
    _note("table", trips_st.sql_name)
    if ent_stems and not (tr_name_stems & ent_stems):
        return None, "unknown_count_grain"
    if not _is_verified_attr(gfact):
        return None, "unverified_gtfs_facts"
    if not gfact.active_services_view or not gfact.active_services_date_col:
        return None, "missing_gtfs_active_view"

    tr_cols = {c.name.lower(): c for c in trips_st.meta.columns}
    rt_cols = {c.name.lower(): c for c in routes_st.meta.columns} if routes_st is not None else {}
    if "service_id" not in tr_cols:
        return None, "missing_gtfs_service_id"

    used_routes_st: SessionTable | None = None
    used_date_flt = False
    where_parts: list[str] = []
    eq_pinned_by_alias: dict[str, set[str]] = {"t": set(), "r": set()}
    act_date_meta = ColumnMeta(gfact.active_services_date_col, "TEXT", gfact.active_services_date_col)
    act_df: Mapping[str, object] = (
        {
            "pattern": "INT_YYYYMMDD", "sql_type": "INTEGER",
            "lexical_order_safe": True, "verified": True, "all_match": True,
        }
        if gfact.active_services_date_col == "service_date"
        else {
            "pattern": "ISO_DATE", "sql_type": "TEXT",
            "lexical_order_safe": True, "verified": True, "all_match": True,
        }
    )

    for flt, b in zip(part.filters, part_bindings):
        period_iso = flt.period is not None and _parse_iso_day(flt.period.start or flt.period.end) is not None
        is_date_flt = (
            period_iso
            or _parse_iso_day(flt.value) is not None
            or (flt.period is not None and b.column_status != BOUND)
            or (
                b.column_status == BOUND
                and b.readings[0].table.lower() in (
                    gfact.calendar_table.lower(), gfact.calendar_dates_table.lower(),
                )
            )
        )
        if is_date_flt:
            used_date_flt = True
            inner_flt = Filter(
                gfact.active_services_date_col,
                value=flt.value,
                period=flt.period,
                polarity="include",
                comparator=flt.comparator,
            )
            d_pred, d_err, _ = _compile_date_predicate(
                act_date_meta, act_df, inner_flt, {act_date_meta.name.lower(): act_date_meta},
            )
            if d_err or d_pred is None:
                return None, d_err or "unparsed_date_filter"
            _note_filter(gfact.active_services_date_col, flt,
                         [flt.period.start, flt.period.end] if flt.period is not None else flt.value, date=True)
            in_kw = "NOT IN" if flt.polarity == EXCLUDE else "IN"
            sid_col = quote_ident(tr_cols["service_id"].name)
            where_parts.append(
                f"t.{sid_col} {in_kw} ("
                f"SELECT {quote_ident('service_id')} FROM {quote_ident(gfact.active_services_view)} "
                f"WHERE {d_pred})"
            )
            continue

        if b.column_status == BOUND:
            rd_tbl, rd_col = b.readings[0].table.lower(), b.readings[0].column.lower()
        elif (
            b.value_status == BOUND
            and len(b.values) == 1
            and _gtfs_allows_unbound_value_col(
                flt, b.values[0].table.lower(), b.values[0].column.lower(), session, trips_st, routes_st,
            )
        ):
            rd_tbl, rd_col = b.values[0].table.lower(), b.values[0].column.lower()
        else:
            return None, "column_unknown"
        if rd_tbl == trips_st.sql_name.lower() and rd_col in tr_cols:
            alias, col_meta = "t", tr_cols[rd_col]
        elif routes_st is not None and rd_tbl == routes_st.sql_name.lower() and rd_col in rt_cols:
            used_routes_st = routes_st
            alias, col_meta = "r", rt_cols[rd_col]
        else:
            return None, "unsupported_gtfs_join"

        tf_err = _check_table_facts_for_name(rd_tbl, shape)
        if tf_err:
            return None, tf_err
        gtfs_tf = next(tf for tf in shape.tables if tf.table.lower() == rd_tbl)
        gtfs_cols = trips_st.meta.columns if alias == "t" else routes_st.meta.columns  # type: ignore[union-attr]
        flt_clauses, is_pin, flt_err = _compile_non_date_col_filter(
            col_meta,
            gtfs_tf,
            flt,
            b,
            lexicon,
            qual=alias,
            has_row_unit_cols=bool(_find_unit_metadata_columns(gtfs_cols)),
        )
        if flt_err:
            return None, flt_err
        where_parts.extend(flt_clauses)
        _note_filter(col_meta.name, flt,
                     b.values[0].value if b.value_status == BOUND and len(b.values) == 1 else flt.value, date=False)
        if is_pin:
            eq_pinned_by_alias[alias].add(col_meta.name.lower())

    from_sql = f"FROM {quote_ident(trips_st.sql_name)} AS t"
    if used_routes_st is not None and (srules.routes_pk not in tr_cols or srules.routes_pk not in rt_cols):
        return None, "missing_gtfs_routes_join"
    tr_excl, tr_g_err = _check_gtfs_table_grain_and_rows(
        trips_st, "t", srules.trips_pk, eq_pinned_by_alias["t"], shape,
    )
    if tr_g_err:
        return None, tr_g_err
    where_parts.extend(tr_excl)
    if used_routes_st is not None:
        rt_excl, rt_g_err = _check_gtfs_table_grain_and_rows(
            used_routes_st, "r", srules.routes_pk, eq_pinned_by_alias["r"], shape,
        )
        if rt_g_err:
            return None, rt_g_err
        where_parts.extend(rt_excl)
        from_sql += (
            f" JOIN {quote_ident(used_routes_st.sql_name)} AS r "
            f"ON t.{quote_ident(tr_cols[srules.routes_pk].name)} = r.{quote_ident(rt_cols[srules.routes_pk].name)}"
        )
    if used_date_flt:
        st_lows = {st.sql_name.lower() for st in session.tables}
        for c_tbl in (gfact.calendar_table.lower(), gfact.calendar_dates_table.lower()):
            if c_tbl and c_tbl in st_lows:
                tf_err = _check_table_facts_for_name(c_tbl, shape)
                if tf_err:
                    return None, tf_err
    where_sql = f" WHERE {' AND '.join(dict.fromkeys(where_parts))}" if where_parts else ""
    return f"SELECT COUNT(*) AS val {from_sql}{where_sql}", ""


def _relation_grain_stems(rel: _Relation) -> set[str]:
    stems = set(_stems(rel.sql_name)) | set(_stems(rel.original_name)) | set(_stems(rel.sheet_name))
    if rel.facts is not None and _is_verified_attr(rel.facts, "unique_keys_verified"):
        stems |= {s for s in _stems(rel.facts.row_is) if s not in ("1", "per")}
        stems |= {s for uk in rel.facts.unique_key_cols for s in _stems(uk)}
    return stems


def _without_ext(name: str) -> str:
    base = Path(name).name
    return base.rsplit(".", 1)[0] if "." in base else base


def _source_matches(source: str, rel: _Relation) -> bool:
    """True when `source`, as the reading writes it, names `rel`'s source: its alias, source id, file name with or
    without its extension, title or table, as a whole or by all its words (the .19 smoke run, 29.11.2026)."""
    s_low = " ".join(source.strip().lower().split())
    if not s_low:
        return False
    file_low = Path(rel.original_file).name.lower()
    names = {
        rel.source_alias.lower(), rel.source_id.lower(), file_low, _without_ext(file_low), rel.title.strip().lower(),
        rel.sql_name.lower(), rel.original_name.lower(), _without_ext(rel.original_name.lower()),
        rel.sheet_name.lower(),
    } - {""}
    if s_low in names or _without_ext(s_low) in names or s_low in rel.original_file.lower():
        return True
    src_bag = set(_stems(source))
    return bool(src_bag) and any(
        src_bag <= set(_stems(text)) for text in (rel.original_file, rel.title) if text
    )


def _tables_with_the_measure(
    part: Part, part_bindings: Sequence[Binding], cands: Sequence[_Relation], lexicon: Lexicon,
) -> list[_Relation]:
    """The tables of the question that the part can only mean when its source is named in words that link to none:
    the one table, the one its bound filters point to, or those holding its measure (its entity's grain for a
    count). More than one is no answer: the caller goes back to the agent."""
    base = [r for r in cands if not r.sql_name.lower().endswith("_wide")]
    if len(base) <= 1:
        return base
    bound = {
        (b.readings[0].table if b.column_status == BOUND else b.values[0].table).lower()
        for b in part_bindings
        if b.column_status == BOUND or (b.value_status == BOUND and len(b.values) == 1)
    }
    if len(bound) == 1:
        return [r for r in base if r.sql_name.lower() in bound]
    if part.op == "COUNT":
        e_stems = set(_stems(part.entity))
        return [r for r in base if e_stems and e_stems & _relation_grain_stems(r)]
    clean_meas, _, has_sum, is_pure_sum = _clean_measure_and_unit(part.measure, lexicon)
    return [
        r for r in base
        if _resolve_measure_column(
            r, clean_meas, "", has_sum, raw_measure=part.measure, is_pure_sum=is_pure_sum,
            entity_text=part.entity, lexicon=lexicon,
        )[0] is not None
    ]


def _resolve_relation(
    part: Part,
    part_bindings: Sequence[Binding],
    relations: Mapping[str, _Relation],
    lexicon: Lexicon | None = None,
) -> tuple[_Relation | None, str]:
    cands = list(relations.values())
    if part.source:
        narrowed = [r for r in cands if _source_matches(part.source, r)]
        if not narrowed:
            only = _tables_with_the_measure(
                part, part_bindings, cands, lexicon if lexicon is not None else _default_lexicon(),
            )
            if len(only) != 1:
                return None, "unknown_source"
            narrowed = [r for r in cands if r.sql_name.lower().removesuffix("_wide") == only[0].sql_name.lower()]
        cands = narrowed

    if part.table:
        t_low = part.table.strip().lower()
        exact = [
            r for r in cands
            if t_low in (r.sql_name.lower(), r.original_name.lower(), r.sheet_name.lower())
        ]
        if len(exact) == 1:
            return exact[0], ""
        t_bag = _bag(part.table)
        bag_hits = [r for r in cands if t_bag and t_bag in (_bag(r.sql_name), _bag(r.original_name))]
        if len(bag_hits) == 1:
            return bag_hits[0], ""
        return None, "ambiguous_table" if (exact or bag_hits) else "unknown_table"

    bound_tbls: set[str] = set()
    for b in part_bindings:
        if b.column_status == BOUND:
            bound_tbls.add(b.readings[0].table.lower())
        elif b.value_status == BOUND and len(b.values) == 1:
            bound_tbls.add(b.values[0].table.lower())
    if len(bound_tbls) > 1:
        return None, "multi_table_join_unsupported"
    if len(bound_tbls) == 1:
        cand_map = {r.sql_name.lower(): r for r in cands}
        rel = cand_map.get(next(iter(bound_tbls)))
        if rel is None:
            return None, "unknown_table"
        e_stems = set(_stems(part.entity))
        if e_stems and len(cands) > 1:
            rel_grain = _relation_grain_stems(rel)
            if not (e_stems & rel_grain):
                other_match = any(
                    not r.sql_name.lower().endswith("_wide")
                    and r.sql_name.lower() != rel.sql_name.lower()
                    and bool(e_stems & _relation_grain_stems(r))
                    for r in cands
                )
                if other_match:
                    return None, "multi_table_join_unsupported"
        return rel, ""

    base_only = [r for r in cands if not r.sql_name.lower().endswith("_wide")]
    if len(base_only) == 1:
        return base_only[0], ""
    return None, "ambiguous_table" if base_only else "unknown_table"


def _unit_stem_vocab(lexicon: Lexicon | None) -> set[str]:
    eff_lex = lexicon if lexicon is not None else _default_lexicon()
    return (
        set(_SI_LOWER_KEYS)
        | {s for phr in eff_lex.units for s in _stems(phr)}
        | {s for k in _unit_column_rules().word_aliases for s in _stems(k)}
    )


def _bound_indicator_value_stem_sets(
    rel: _Relation,
    part: Part,
    part_bindings: Sequence[Binding],
    unit_vocab: set[str],
) -> tuple[frozenset[str], ...]:
    rel_low = rel.sql_name.lower()
    cmap = rel.col_map()
    ind_stems = _shape_lexicon_rules().indicator_col_stems
    out: list[frozenset[str]] = []
    for flt, b in zip(part.filters, part_bindings):
        if (
            flt.polarity != EXCLUDE
            and flt.comparator == EQUALS
            and flt.period is None
            and b.value_status == BOUND
            and len(b.values) == 1
            and b.values[0].table.lower() == rel_low
        ):
            cand_col = cmap.get(b.values[0].column.lower())
            if cand_col is not None and bool(
                (set(_stems(cand_col.name)) | set(_stems(cand_col.original))) & ind_stems
            ):
                for raw_v in (b.values[0].value, flt.value):
                    v_raw = set(_stems(raw_v))
                    out.append(frozenset({s for s in v_raw if s not in unit_vocab} or v_raw))
    return tuple(out)


def _lookup_wide_year_col(
    cmap: Mapping[str, ColumnMeta], chosen_pfx: str, yr_str: str,
) -> ColumnMeta | None:
    y_low = yr_str.lower()
    if chosen_pfx == "c":
        return cmap.get(f"c_{y_low}") or cmap.get(y_low)
    return cmap.get(f"{chosen_pfx.lower()}_{y_low}")


def _wide_group_milli_mega_compatible(
    probe: str, g: tuple[str, str, str, str], rel: _Relation,
) -> bool:
    sample_col = _lookup_wide_year_col(rel.col_map(), g[0], g[1])
    col_ref = (
        sample_col.original
        if (sample_col is not None and _milli_mega_by_low(sample_col.original))
        else g[0]
    )
    return _same_milli_mega_case(probe, f"{g[3]} {col_ref}")


def _select_wide_year_group(
    rel: _Relation,
    groups: Sequence[tuple[str, str, str, str]],
    clean_meas: str,
    eff_unit: str,
    *,
    is_pure_sum: bool = False,
    ind_val_sets: Sequence[frozenset[str]] = (),
    lexicon: Lexicon | None = None,
) -> tuple[tuple[str, str, str, str] | None, str]:
    if is_pure_sum:
        return None, "ambiguous_wide_group"
    eff_lex = lexicon if lexicon is not None else _default_lexicon()
    unit_vocab = _unit_stem_vocab(eff_lex)
    q_rate_sig = _canonical_rate_signature(clean_meas, eff_lex, is_column=False)
    meas_is_rate = _is_rate_phrase(clean_meas, eff_lex)
    raw_m = set(_stems(clean_meas))
    m_stems = {s for s in raw_m if s not in unit_vocab} or raw_m
    if not meas_is_rate and not m_stems:
        return None, "ambiguous_wide_group"

    title_cands = () if " · " in rel.title else (rel.title,)
    lbl_sems = [
        frozenset(sem)
        for lbl in (rel.sql_name, rel.original_name, rel.sheet_name, *title_cands)
        if lbl and (sem := {s for s in _stems(lbl) if s not in unit_vocab})
    ]
    m_fset = frozenset(m_stems)

    cands: list[tuple[str, str, str, str]] = []
    for g in groups:
        if not _wide_group_milli_mega_compatible(clean_meas, g, rel):
            continue
        if g[0] == "c":
            if not meas_is_rate and (m_fset in lbl_sems or m_fset in ind_val_sets):
                cands.append(g)
            continue
        g_rate_sig = _canonical_rate_signature(g[0], eff_lex, is_column=True)
        if meas_is_rate or g_rate_sig is not None:
            if q_rate_sig is not None and g_rate_sig is not None and q_rate_sig == g_rate_sig:
                cands.append(g)
            continue
        pfx_stems = set(_stems(g[0]))
        pfx_sem = {s for s in pfx_stems if s not in unit_vocab} or pfx_stems
        if m_stems == pfx_sem:
            cands.append(g)

    if len(cands) == 1:
        chosen = cands[0]
        if eff_unit and chosen[3] and _unit_conversion(chosen[3], eff_unit) is None:
            return None, "unit_mismatch"
        return chosen, ""
    if len(cands) > 1 and eff_unit:
        exact_u = [g for g in cands if g[3].strip().lower() == eff_unit.strip().lower()]
        conv_u = exact_u or [g for g in cands if g[3] and _unit_conversion(g[3], eff_unit) is not None]
        if len(conv_u) == 1:
            return conv_u[0], ""
    return None, "ambiguous_wide_group"


def _resolve_measure_column(
    rel: _Relation,
    measure_text: str,
    req_unit: str,
    has_sum_phrase: bool,
    *,
    raw_measure: str = "",
    is_pure_sum: bool = False,
    entity_text: str = "",
    year_override: str = "",
    wide_unit: str = "",
    ind_val_sets: Sequence[frozenset[str]] = (),
    lexicon: Lexicon | None = None,
    part: Part | None = None,
) -> tuple[ColumnMeta | None, str]:
    """The measure column of the words; when they find none, or several, the column the model chose in phase 6
    (29.11.2026) for `part`, only when sql/agreement.py agrees: among those the words found, sharing a word with them,
    and keeping their rate, milli or mega, scale and percentage. The unit always stays the words'."""
    among: list[ColumnMeta] = []
    found, err = _measure_column_of_words(
        rel, measure_text, req_unit, has_sum_phrase, raw_measure=raw_measure, is_pure_sum=is_pure_sum,
        entity_text=entity_text, year_override=year_override, wide_unit=wide_unit, ind_val_sets=ind_val_sets,
        lexicon=lexicon, among=among,
    )
    if found is not None or err not in ("unknown_measure_column", "ambiguous_measure_column") or part is None:
        return found, err
    picked = _chosen_column([c for c in rel.columns if c.name not in ("_row", "_block")], part.measure_column)
    if picked is None:
        return found, err
    eff_lex = lexicon if lexicon is not None else _default_lexicon()
    ctx = _AGREE.get()
    percent = ((str(getattr(part, "answer_type", "") or "") or ctx.answer_type) == "percentage"
               or _says_share(f"{raw_measure} {measure_text}", eff_lex))

    def check(col: ColumnMeta) -> bool:
        return _chosen_measure_agrees(rel, col, measure_text, raw_measure, eff_lex, percent=percent, op=part.op)

    if not choice_agrees(picked, f"{raw_measure} {measure_text}", [c.name for c in among], ctx.rules, check=check):
        return found, err
    return picked, ""


@dataclass(frozen=True)
class _AgreeContext:
    """What the agreement of a chosen column reads while compile_plan runs: the rules of the run and the reading's
    answer type when it is the type of its one part."""
    rules: AgreementRules = AgreementRules()
    answer_type: str = ""


_AGREE: ContextVar[_AgreeContext] = ContextVar("d4_agree", default=_AgreeContext())


def _says_share(words: str, eff_lex: Lexicon) -> bool:
    """True when the words say a share: a phrase of the lexicon's SHARE op ("share", "proportion", ...)."""
    have = set(_stems(words))
    return any(stems and stems <= have for phrase in eff_lex.phrases["ops"].get("SHARE", ())
               for stems in (set(_stems(phrase)),))


def _column_rate_signatures(c: ColumnMeta, eff_lex: Lexicon) -> set[str]:
    rate_srcs = (
        (c.original,)
        if c.original.strip() and sanitize_ident(c.original).lower() == c.name.lower()
        else (c.name, c.original)
    )
    return {sig for s in rate_srcs if (sig := _canonical_rate_signature(s, eff_lex, is_column=True)) is not None}


def _header_tokens(text: str) -> set[str]:
    return {tok.lower() for tok in _NAME_TOKEN_RE.findall(text)}


def _chosen_measure_agrees(rel: _Relation, col: ColumnMeta, measure_text: str, raw_measure: str,
                           eff_lex: Lexicon, *, percent: bool, op: str) -> bool:
    """True when a chosen measure column passes the checks the words pass (reviews 1 and 2 of phases 5 and 6,
    29.11.2026): milli and mega as written, the same rate, the same scale words (thousands, millions), and a
    percentage (`percent`: the answer type or a share in the words, or a percentage word) only from a percentage
    column or a SHARE computation, never from a plain absolute column; an absolute measure never from a percentage."""
    words = raw_measure.strip() or measure_text
    if not all(_col_milli_mega_compatible(probe, col) for probe in (raw_measure, measure_text) if probe.strip()):
        return False
    q_sig = _canonical_rate_signature(measure_text, eff_lex, is_column=False)
    col_sigs = _column_rate_signatures(col, eff_lex)
    col_rate = bool(col_sigs) or _is_rate_phrase(col.name, eff_lex) or _is_rate_phrase(col.original, eff_lex)
    if (_is_rate_phrase(measure_text, eff_lex) or col_rate) and (q_sig is None or q_sig not in col_sigs):
        return False
    rules = _unit_column_rules()
    header = _header_tokens(col.name) | _header_tokens(col.original)
    ufact = _unit_fact_for_col(rel.facts, col.name)
    col_pct = bool(header & rules.pct_tokens) or (ufact is not None and (
        str(ufact.get("unit") or "").strip() == "%" or str(ufact.get("scale") or "") in ("0_1", "0_100")))
    wants_pct = percent or bool(_header_tokens(words) & rules.pct_tokens)
    if (wants_pct and not col_pct and op != "SHARE") or (col_pct and not wants_pct):
        return False
    scale = {stem for word in rules.scale_words for stem in _stems(word)}
    return (set(_stems(words)) & scale) == (set(_stems(f"{col.name} {col.original}")) & scale)


def _measure_column_of_words(
    rel: _Relation,
    measure_text: str,
    req_unit: str,
    has_sum_phrase: bool,
    *,
    raw_measure: str = "",
    is_pure_sum: bool = False,
    entity_text: str = "",
    year_override: str = "",
    wide_unit: str = "",
    ind_val_sets: Sequence[frozenset[str]] = (),
    lexicon: Lexicon | None = None,
    among: list[ColumnMeta] | None = None,
) -> tuple[ColumnMeta | None, str]:
    """The measure column the words name; `among` gets the columns of an ambiguous answer."""
    cols = [c for c in rel.columns if c.name not in ("_row", "_block")]
    if not cols:
        return None, "unknown_measure_column"

    if year_override and rel.facts is not None and rel.facts.wide_year_groups:
        if not _is_verified_attr(rel.facts, "wide_years_verified"):
            return None, "unverified_wide_years"
        chosen_g, wg_err = _select_wide_year_group(
            rel,
            rel.facts.wide_year_groups,
            measure_text,
            req_unit or wide_unit,
            is_pure_sum=is_pure_sum,
            ind_val_sets=ind_val_sets,
            lexicon=lexicon,
        )
        if chosen_g is None:
            return None, wg_err
        chosen_pfx, _, _, grp_unit = chosen_g
        found_y = _lookup_wide_year_col(rel.col_map(), chosen_pfx, year_override)
        return (
            (ColumnMeta(found_y.name, found_y.sql_type, found_y.original, grp_unit), "")
            if found_y is not None
            else (None, "missing_year_column")
        )

    eff_lex = lexicon if lexicon is not None else _default_lexicon()
    for probe in (raw_measure, measure_text):
        p_s = probe.strip()
        p_low = p_s.lower()
        if not p_low:
            continue
        p_is_rate = _is_rate_phrase(p_s, eff_lex)
        exact_hits = [
            c for c in cols
            if _col_milli_mega_compatible(p_s, c) and (
                p_s in (c.name, c.original.strip())
                if (p_is_rate or _is_rate_phrase(c.name, eff_lex) or _is_rate_phrase(c.original, eff_lex))
                else p_low in (c.name.lower(), c.original.strip().lower())
            )
        ]
        if len(exact_hits) == 1:
            return exact_hits[0], ""
        p_bag = _bag(probe)
        if p_bag and not p_is_rate:
            bag_matches = [
                c for c in cols
                if not _is_rate_phrase(c.name, eff_lex)
                and not _is_rate_phrase(c.original, eff_lex)
                and p_bag in (_bag(c.name), _bag(c.original))
                and _col_milli_mega_compatible(p_s, c)
            ]
            if len(bag_matches) == 1:
                return bag_matches[0], ""
            if len(bag_matches) > 1:
                (among if among is not None else []).extend(bag_matches)
                return None, "ambiguous_measure_column"

    unit_vocab = _unit_stem_vocab(eff_lex)
    q_rate_sig = _canonical_rate_signature(measure_text, eff_lex, is_column=False)
    meas_is_rate = _is_rate_phrase(measure_text, eff_lex)
    raw_m_stems = set(_stems(measure_text))
    m_stems = {s for s in raw_m_stems if s not in unit_vocab} or raw_m_stems
    e_stems = set(_stems(entity_text))
    if (q_rate_sig is not None or m_stems) and not is_pure_sum:
        stem_hits: list[ColumnMeta] = []
        for c in cols:
            c_rate_sigs = _column_rate_signatures(c, eff_lex)
            if meas_is_rate or c_rate_sigs:
                if q_rate_sig is not None and q_rate_sig in c_rate_sigs:
                    stem_hits.append(c)
                continue
            n_st = set(_stems(c.name))
            o_st = set(_stems(c.original))
            n_sem = {s for s in n_st if s not in unit_vocab} or n_st
            o_sem = {s for s in o_st if s not in unit_vocab} or o_st
            cand_sets = {frozenset(s) for s in (n_st, n_sem, o_st, o_sem) if s}
            if _col_milli_mega_compatible(measure_text, c) and (
                frozenset(m_stems) in cand_sets or (e_stems and frozenset(m_stems | e_stems) in cand_sets)
            ):
                stem_hits.append(c)
        if len(stem_hits) == 1:
            return stem_hits[0], ""
        if len(stem_hits) > 1:
            (among if among is not None else []).extend(stem_hits)
            return None, "ambiguous_measure_column"

    if (is_pure_sum or (has_sum_phrase and not m_stems)) and rel.facts is not None and rel.facts.total_columns:
        if any(not _is_verified_total_col(tc) for tc in rel.facts.total_columns):
            return None, "unverified_total_column"
        verified_tc = [tc for tc in rel.facts.total_columns if _is_verified_total_col(tc)]
        if len(verified_tc) == 1 and verified_tc[0].column.lower() in rel.col_map():
            return rel.col_map()[verified_tc[0].column.lower()], ""

    _ = req_unit
    return None, "unknown_measure_column"


def _chosen_column(cols: Sequence[ColumnMeta], chosen: str) -> ColumnMeta | None:
    """The column of `cols` named `chosen` (a phase 6 choice, 29.11.2026), in any case; None without one."""
    wanted = chosen.strip().lower()
    return next((c for c in cols if c.name.lower() == wanted), None) if wanted else None


def _resolve_entity_column(rel: _Relation, entity_text: str, chosen: str = "") -> tuple[ColumnMeta | None, str]:
    """The entity column of the words; when they find none, or several, the column chosen in phase 6, only when
    sql/agreement.py agrees (review 2 of phases 5 and 6, 29.11.2026)."""
    among: list[ColumnMeta] = []
    found, err = _entity_column_of_words(rel, entity_text, among)
    cols = [c for c in rel.columns if c.name not in ("_row", "_block")]
    picked = _chosen_column(cols, chosen)
    if found is not None or picked is None:
        return found, err
    if not choice_agrees(picked, entity_text, [c.name for c in among], _AGREE.get().rules):
        return found, err
    return picked, ""


def _entity_column_of_words(rel: _Relation, entity_text: str,
                            among: list[ColumnMeta]) -> tuple[ColumnMeta | None, str]:
    """The entity column the words name; `among` gets the columns of an ambiguous answer."""
    cols = [c for c in rel.columns if c.name not in ("_row", "_block")]
    e_low = entity_text.strip().lower()
    if e_low:
        exact_s = [c for c in cols if e_low in (c.name.lower(), c.original.strip().lower())]
        if len(exact_s) == 1:
            return exact_s[0], ""
    e_bag = _bag(entity_text)
    if e_bag:
        exact = [c for c in cols if e_bag in (_bag(c.name), _bag(c.original))]
        if len(exact) == 1:
            return exact[0], ""
        if len(exact) > 1:
            among.extend(exact)
            return None, "ambiguous_entity_column"
    e_stems = frozenset(_stems(entity_text))
    if e_stems:
        stem_eq = [
            c for c in cols
            if e_stems in (frozenset(_stems(c.name)), frozenset(_stems(c.original)))
        ]
        if len(stem_eq) == 1:
            return stem_eq[0], ""
        if len(stem_eq) > 1:
            among.extend(stem_eq)
            return None, "ambiguous_entity_column"
    return None, "unknown_entity_column"


def _null_marker_info(
    facts: TableShapeFactsLike | None, col_name: str,
) -> Mapping[str, object] | None:
    for nm in (facts.null_markers if facts is not None else ()):
        if str(nm.get("column") or "").lower() == col_name.lower():
            return nm
    return None


def _col_null_markers(facts: TableShapeFactsLike | None, col_name: str) -> tuple[str, ...]:
    nm = _null_marker_info(facts, col_name)
    if nm is None:
        return ()
    if str(nm.get("sql_type") or "") in ("INTEGER", "REAL") and nm.get("documented_in_source", False) is not True:
        return ()
    return tuple(str(m) for m in (nm.get("markers") or ()))  # type: ignore[union-attr]


def _is_suppressed_nm(nm: Mapping[str, object]) -> bool:
    if bool(nm.get("from_markers_table")):
        return True
    raw_mks = [str(m) for m in (nm.get("markers") or ())]  # type: ignore[union-attr]
    return (
        nm.get("documented_in_source", False) is not True
        and any(m.strip().startswith("[") and m.strip().endswith("]") for m in raw_mks)
    )


def _text_null_marker_guards(qcol: str, raw_mks: Sequence[str]) -> list[str]:
    tcol = f"TRIM({qcol})"
    guards = [f"{qcol} IS NOT NULL", f"{tcol} != ''"]
    if len(raw_mks) == 1:
        guards.append(f"{tcol} != {quote_literal(raw_mks[0])}")
    elif len(raw_mks) > 1:
        guards.append(f"{tcol} NOT IN ({', '.join(quote_literal(m) for m in raw_mks)})")
    return guards


def _documented_numeric_sentinel_guards(
    qcol: str, nm: Mapping[str, object], raw_mks: Sequence[str],
) -> tuple[list[str], str]:
    if nm.get("documented_in_source", False) is not True:
        return [], "undocumented_numeric_sentinel"
    guards = [f"{qcol} IS NOT NULL"]
    for mk in raw_mks:
        f_mk = _as_finite_float(mk)
        if f_mk is None:
            return [], "invalid_null_marker"
        guards.append(f"{qcol} != {_format_num_sql(f_mk)}")
    return guards, ""


def _compile_target_col_null_guards(
    facts: TableShapeFactsLike | None, col_meta: ColumnMeta,
) -> tuple[list[str], str]:
    qcol = quote_ident(col_meta.name)
    nm = _null_marker_info(facts, col_meta.name)
    if nm is not None:
        if not _is_verified_map(nm):
            return [], "unverified_null_markers"
        if _is_suppressed_nm(nm):
            return [], "suppressed_markers"
        raw_mks = [str(m) for m in (nm.get("markers") or ())]  # type: ignore[union-attr]
        if str(nm.get("sql_type") or col_meta.sql_type) == "TEXT":
            return _text_null_marker_guards(qcol, raw_mks), ""
        return _documented_numeric_sentinel_guards(qcol, nm, raw_mks)
    if col_meta.sql_type == "TEXT":
        return [f"{qcol} IS NOT NULL", f"TRIM({qcol}) != ''"], ""
    return [f"{qcol} IS NOT NULL"], ""


def _numeric_col_expr_and_guards(
    col: ColumnMeta,
    facts: TableShapeFactsLike | None,
    *,
    for_agg: bool = False,
    qual: str = "",
) -> tuple[str | None, list[str], str]:
    qcol = f"{qual}.{quote_ident(col.name)}" if qual else quote_ident(col.name)
    nm = _null_marker_info(facts, col.name)
    if nm is not None:
        if not _is_verified_map(nm):
            return None, [], "unverified_null_markers"
        if nm.get("from_markers_table"):
            if for_agg:
                return None, [], "suppressed_markers"
        else:
            eff_sql_type = str(nm.get("sql_type") or col.sql_type)
            if eff_sql_type == "TEXT" and nm.get("numeric_castable", False) is not True:
                return None, [], "non_castable_text_measure"
            raw_mks = [str(m) for m in (nm.get("markers") or ())]  # type: ignore[union-attr]
            if eff_sql_type == "TEXT":
                if _is_suppressed_nm(nm):
                    return None, [], "suppressed_markers"
                return f"CAST({qcol} AS REAL)", _text_null_marker_guards(qcol, raw_mks), ""
            guards, g_err = _documented_numeric_sentinel_guards(qcol, nm, raw_mks)
            return (None, [], g_err) if g_err else (qcol, guards, "")

    if col.sql_type == "TEXT":
        return None, [], "non_numeric_measure_column"
    return qcol, [f"{qcol} IS NOT NULL"], ""


def _unit_fact_for_col(
    facts: TableShapeFactsLike | None, col_name: str,
) -> Mapping[str, object] | None:
    for u in (facts.units if facts is not None else ()):
        if str(u.get("column") or "").lower() == col_name.lower():
            return u
    return None


def _table_has_varies_by_row_units(facts: TableShapeFactsLike | None) -> bool:
    return any(
        str(u.get("unit") or "") == "varies_by_row"
        for u in (facts.units if facts is not None else ())
    )


def _find_unit_metadata_columns(columns: Sequence[ColumnMeta]) -> list[ColumnMeta]:
    rules = _unit_column_rules()
    found: list[ColumnMeta] = []
    for c in columns:
        if c.name in ("_row", "_block") or c.sql_type != "TEXT":
            continue
        c_names = {c.name.lower(), sanitize_ident(c.original).lower()} - {""}
        if c_names & rules.exclude_names:
            continue
        if bool(c_names & rules.exact_names) or any(cn.endswith(rules.suffixes) for cn in c_names):
            found.append(c)
    return found


def _check_row_unit_columns(rel: _Relation) -> bool:
    return bool(_find_unit_metadata_columns(rel.columns))


def _compile_non_date_col_filter(
    col_meta: ColumnMeta,
    facts: TableShapeFactsLike | None,
    flt: Filter,
    b: Binding,
    lexicon: Lexicon,
    *,
    qual: str = "",
    has_row_unit_cols: bool = False,
) -> tuple[list[str], bool, str]:
    qcol = f"{qual}.{quote_ident(col_meta.name)}" if qual else quote_ident(col_meta.name)
    is_exact_eq = flt.polarity != EXCLUDE and flt.comparator == EQUALS and flt.period is None
    nm = _null_marker_info(facts, col_meta.name)
    if nm is not None:
        if not _is_verified_map(nm):
            return [], False, "unverified_null_markers"
        if _is_suppressed_nm(nm):
            return [], False, "suppressed_markers"
        if (
            str(nm.get("sql_type") or col_meta.sql_type) != "TEXT"
            and nm.get("documented_in_source", False) is not True
        ):
            return [], False, "undocumented_numeric_sentinel"

    is_bound_eq = b.value_status == BOUND and bool(b.values) and flt.comparator == EQUALS and flt.period is None
    # A text value the binding did not find in the data is no verified fact (review of ctdd/d4-3, 29.11.2026); a
    # number in a text column of numbers with verified markers is compared as a number below.
    is_text_eq = (
        col_meta.sql_type == "TEXT"
        and flt.comparator == EQUALS
        and flt.period is None
        and (nm is None or _NUM_HEAD_RE.fullmatch(flt.value.strip()) is None)
    )
    if is_text_eq and not is_bound_eq:
        return [], False, "unverified_filter_value"
    if is_bound_eq:
        eq_val = b.values[0].value
        clauses: list[str] = []
        if flt.polarity == EXCLUDE and col_meta.sql_type == "TEXT" and nm is not None:
            clauses.extend(_text_null_marker_guards(qcol, _col_null_markers(facts, col_meta.name)))
        is_tr_val = col_meta.sql_type == "TEXT" and any(
            tr.column.lower() == col_meta.name.lower() and eq_val in tr.values
            for tr in (facts.total_rows if facts is not None else ())
        )
        eq_lhs = f"TRIM({qcol})" if is_tr_val else qcol
        clauses.append(_compile_cmp_sql(eq_lhs, EQUALS, flt.polarity, quote_literal(eq_val)))
        return clauses, is_exact_eq, ""

    out_clauses: list[str] = []
    if nm is not None:
        col_expr, mk_guards, mk_err = _numeric_col_expr_and_guards(col_meta, facts, qual=qual)
        if col_expr is None:
            return [], False, mk_err
        out_clauses.extend(mk_guards)
    elif col_meta.sql_type == "TEXT":
        return [], False, "non_numeric_text_comparison"
    else:
        col_expr = qcol

    uf = _unit_fact_for_col(facts, col_meta.name)
    if uf is not None:
        if not _is_verified_map(uf):
            return [], False, "unverified_unit_fact"
        if uf.get("unit") == "varies_by_row":
            return [], False, "mixed_row_units"
    flt_col_u = str(uf.get("unit") or "").strip() if uf is not None else ""
    if not flt_col_u and (_table_has_varies_by_row_units(facts) or has_row_unit_cols):
        return [], False, "mixed_row_units"

    if flt.period is not None:
        n_lo, err_lo = _parse_numeric_filter_value(flt.period.start, flt_col_u, lexicon)
        n_hi, err_hi = _parse_numeric_filter_value(flt.period.end, flt_col_u, lexicon)
        if n_lo is None or n_hi is None:
            return [], False, err_lo or err_hi
        out_clauses.append(_compile_cmp_sql(col_expr, "between", flt.polarity, n_lo, n_hi))
        return out_clauses, False, ""

    if flt.comparator == "between":
        return [], False, "missing_between_bounds"
    n_lit, n_err = _parse_numeric_filter_value(flt.value, flt_col_u, lexicon)
    if n_lit is None:
        return [], False, n_err
    out_clauses.append(_compile_cmp_sql(col_expr, flt.comparator, flt.polarity, n_lit))
    return out_clauses, is_exact_eq, ""


def _compile_part_filters(
    rel: _Relation,
    part: Part,
    part_bindings: Sequence[Binding],
    lexicon: Lexicon,
    session: SqlSession | None,
) -> tuple[list[str], set[str], str, str]:
    """Returns `(where_clauses, eq_pinned_cols_lower, year_override, error_reason)`."""
    _ = session
    col_map = rel.col_map()
    facts = rel.facts
    df_by_col: dict[str, Mapping[str, object]] = {}
    for d in (facts.date_formats if facts is not None else ()):
        df_by_col[str(d.get("column") or "").lower()] = d
        iso_k = str(d.get("iso_column") or "").lower()
        if iso_k:
            df_by_col.setdefault(iso_k, d)
    split_cols = {c.lower() for grp in (facts.split_date_cols if facts is not None else ()) for c in grp}
    active_end_cols = {
        str(e.get("column") or "").lower() for e in (facts.nullable_active_end_cols if facts is not None else ())
    }

    where_clauses: list[str] = []
    eq_pinned_cols: set[str] = set()
    has_block = False
    year_override = ""

    for flt, b in zip(part.filters, part_bindings):
        if b.column_status == UNKNOWN:
            blk_val = (
                b.values[0].value
                if (b.value_status == BOUND and len(b.values) == 1 and b.values[0].column == "_block") else ""
            )
            if not blk_val and facts is not None and len(facts.block_values) >= 2 and flt.value:
                blk_hits = [bv for bv in facts.block_values if bv.casefold() == flt.value.strip().casefold()]
                blk_val = blk_hits[0] if len(blk_hits) == 1 else ""
            if blk_val and flt.period is None and flt.comparator == EQUALS:
                where_clauses.append(
                    _compile_cmp_sql(quote_ident("_block"), EQUALS, flt.polarity, quote_literal(blk_val))
                )
                _note_filter("_block", flt, blk_val, date=False)
                if flt.polarity != EXCLUDE:
                    has_block = True
                    eq_pinned_cols.add("_block")
                continue
            if (
                facts is not None
                and facts.wide_year_groups
                and flt.polarity != EXCLUDE
                and flt.comparator == EQUALS
                and flt.period is None
                and _YEAR_ONLY_RE.fullmatch(flt.value.strip()) is not None
            ):
                if not _is_verified_attr(facts, "wide_years_verified"):
                    return [], set(), "", "unverified_wide_years"
                year_override = flt.value.strip()
                # The year picks the measure's column of a wide table: a filter with no column.
                _note_filter(None, flt, year_override, date=False)
                continue
            if not _is_stem_subset_value_bound(flt, b, rel.columns):
                return [], set(), "", "column_unknown"
            rd = Reading(b.values[0].table, b.values[0].column)
        else:
            rd = b.readings[0]
        if rd.flag:
            flag_meta = col_map.get(rd.flag.lower())
            if flag_meta is None:
                return [], set(), "", "column_unknown"
            where_clauses.append(f"{quote_ident(flag_meta.name)} = {quote_literal(rd.flag_true)}")
            eq_pinned_cols.add(flag_meta.name.lower())
            _note("filters", {"column": flag_meta.name, "comparator": EQUALS, "value": rd.flag_true,
                              "polarity": "include", "date": False})

        col_meta = col_map.get(rd.column.lower())
        if col_meta is None:
            return [], set(), "", "column_unknown"
        c_low = col_meta.name.lower()
        if c_low in split_cols:
            return [], set(), "", "unsupported_date_format"
        if c_low in active_end_cols:
            return [], set(), "", "nullable_active_end_date"

        nm = _null_marker_info(facts, col_meta.name)
        if nm is not None:
            if not _is_verified_map(nm):
                return [], set(), "", "unverified_null_markers"
            if _is_suppressed_nm(nm):
                return [], set(), "", "suppressed_markers"
            if (
                str(nm.get("sql_type") or col_meta.sql_type) != "TEXT"
                and nm.get("documented_in_source", False) is not True
            ):
                return [], set(), "", "undocumented_numeric_sentinel"

        df_entry = df_by_col.get(c_low) or (df_by_col.get(c_low[:-4]) if c_low.endswith("_iso") else None)
        period_is_iso = flt.period is not None and _parse_iso_day(flt.period.start or flt.period.end) is not None
        is_date_col = (
            df_entry is not None
            or col_meta.unit in ISO_DATE_UNITS
            or c_low.endswith("_iso")
            or (col_meta.sql_type == "TEXT" and (period_is_iso or _parse_iso_day(flt.value) is not None))
        )
        if is_date_col:
            col_mks = _col_null_markers(facts, col_meta.name)
            _note_queried(None)
            d_pred, d_err, d_pin = _compile_date_predicate(
                col_meta,
                df_entry,
                flt,
                col_map,
                null_markers=col_mks,
            )
            if d_pred is None:
                return [], set(), "", d_err
            where_clauses.append(d_pred)
            if d_pin:
                eq_pinned_cols.add(c_low)
            _note_filter(_QUERIED.get() or col_meta.name, flt,
                         [flt.period.start, flt.period.end] if flt.period is not None else flt.value, date=True)
            continue

        flt_clauses, is_pin, flt_err = _compile_non_date_col_filter(
            col_meta, facts, flt, b, lexicon, has_row_unit_cols=_check_row_unit_columns(rel),
        )
        if flt_err:
            return [], set(), "", flt_err
        where_clauses.extend(flt_clauses)
        _note_filter(col_meta.name, flt,
                     b.values[0].value if b.value_status == BOUND and len(b.values) == 1 else flt.value, date=False)
        if is_pin:
            eq_pinned_cols.add(c_low)
            if c_low == "_block":
                has_block = True

    if facts is not None and len(facts.block_values) >= 2 and not has_block:
        return [], set(), "", "ambiguous_block"

    return where_clauses, eq_pinned_cols, year_override, ""


def _check_unpinned_total_rows(facts: TableShapeFactsLike | None, eq_pinned_cols: set[str]) -> str:
    for tr in (facts.total_rows if facts is not None else ()):
        if tr.values and not _is_verified_total_row(tr) and tr.column.lower() not in eq_pinned_cols:
            return "unverified_total_row"
    return ""


def _exclude_total_rows_clauses(
    facts: TableShapeFactsLike | None,
    eq_pinned_cols: set[str],
    *,
    nonnull_col: str = "",
    qual: str = "",
) -> list[str]:
    out: list[str] = []
    for tr in (facts.total_rows if facts is not None else ()):
        if tr.column.lower() in eq_pinned_cols or not tr.values:
            continue
        qtr = f"{qual}.{quote_ident(tr.column)}" if qual else quote_ident(tr.column)
        t_qtr = f"TRIM({qtr})"
        neq = (
            f"{t_qtr} != {quote_literal(tr.values[0])}"
            if len(tr.values) == 1
            else f"{t_qtr} NOT IN ({', '.join(quote_literal(v) for v in tr.values)})"
        )
        if nonnull_col and tr.column.lower() == nonnull_col.lower():
            out.extend((f"{qtr} IS NOT NULL", neq))
        else:
            out.append(f"({qtr} IS NULL OR {neq})")
    return out


def _compile_count_sql(
    rel: _Relation,
    facts: TableShapeFactsLike,
    part: Part,
    where_clauses: list[str],
    eq_pinned_cols: set[str],
) -> tuple[str | None, str]:
    tr_err = _check_unpinned_total_rows(facts, eq_pinned_cols)
    if tr_err:
        return None, tr_err

    ent_stems = set(_stems(part.entity))
    rules = _AGREE.get().rules

    def settled(names: Sequence[str], found: list[str]) -> list[str]:
        """The key columns of the words; for words that name none or several, the one chosen in phase 6 when it is
        among `names` and sql/agreement.py agrees (review 2 of phases 5 and 6, 29.11.2026)."""
        chosen = next((name for name in names if part.entity_column and name.lower() == part.entity_column.lower()),
                      None)
        if len(found) == 1 or chosen is None:
            return found
        col = rel.col_map().get(chosen.lower()) or ColumnMeta(chosen, "TEXT", chosen)
        return [chosen] if choice_agrees(col, part.entity, found, rules) else found

    count_expr = "COUNT(*)"
    m2o_guards: list[str] = []
    m2o_nonnull = ""
    if facts.many_to_one_keys:
        by_words = [m.column for m in facts.many_to_one_keys
                    if set(_stems(m.column)) and set(_stems(m.column)) <= ent_stems]
        keep = settled([m.column for m in facts.many_to_one_keys], by_words)
        m2o_hits = [m for m in facts.many_to_one_keys if m.column in keep]
        if len(m2o_hits) > 1:
            return None, "ambiguous_count_grain"
        if len(m2o_hits) == 1:
            if not _is_verified_attr(m2o_hits[0]):
                return None, "unverified_grain"
            m2o_col = rel.col_map().get(m2o_hits[0].column.lower()) or ColumnMeta(
                m2o_hits[0].column, "TEXT", m2o_hits[0].column,
            )
            m2o_guards, m2o_err = _compile_target_col_null_guards(facts, m2o_col)
            if m2o_err:
                return None, m2o_err
            m2o_nonnull = m2o_col.name
            count_expr = f"COUNT(DISTINCT {quote_ident(m2o_col.name)})"

    if count_expr == "COUNT(*)":
        if not _is_verified_attr(facts, "unique_keys_verified"):
            return None, "unverified_grain"
        key_cols = tuple(facts.unique_key_cols)
        key_hits = settled(key_cols, [uk for uk in key_cols if ent_stems & set(_stems(uk))])
        # D4 reads the kind of key D3 found, never the number or names of its columns (re-review 2 of ctdd/d4-3).
        key_kind = str(getattr(facts, "key_kind", "") or "")
        if key_kind in ("single", "alternative"):
            # Each key column is unique alone: the entity is one of them or the grain of the table (names and row).
            table_stems = (
                set(_stems(rel.sql_name))
                | set(_stems(rel.original_name))
                | set(_stems(rel.sheet_name))
                | {s for s in _stems(facts.row_is) if s not in ("1", "per")}
            )
            if not (key_hits or ent_stems & table_stems):
                return None, "unknown_count_grain"
        elif key_kind != "composite":
            return None, "missing_key_kind"
        else:
            # A composite key, by the key itself and never by the table's name (re-review of ctdd/d4-3, 29.11.2026):
            # the one key column the entity names counts as rows only when every other key column is pinned by an
            # equality filter, else as its distinct values; any other entity goes back to the agent.
            if len(key_hits) != 1:
                return None, "unknown_count_grain"
            key_col = rel.col_map().get(key_hits[0].lower())
            if key_col is None:
                return None, "unknown_count_grain"
            others_pinned = all(uk.lower() in eq_pinned_cols for uk in key_cols if uk != key_hits[0])
            if not others_pinned:
                m2o_guards, key_err = _compile_target_col_null_guards(facts, key_col)
                if key_err:
                    return None, key_err
                m2o_nonnull = key_col.name
                count_expr = f"COUNT(DISTINCT {quote_ident(key_col.name)})"

    all_where = list(dict.fromkeys([
        *where_clauses,
        *_exclude_total_rows_clauses(facts, eq_pinned_cols, nonnull_col=m2o_nonnull),
        *m2o_guards,
    ]))
    where_sql = f" WHERE {' AND '.join(all_where)}" if all_where else ""
    return f"SELECT {count_expr} AS val FROM {quote_ident(rel.sql_name)}{where_sql}", ""


def _names_a_unit(col: ColumnMeta) -> bool:
    """True when a word of the column's header is a unit of the lexicon ("area_m2", "Area (m2)", "m2_per_person").
    The word "in" is a preposition here, and a unit of one letter counts only after the first word and as written in
    lowercase ("weight_g", never the label "Category G")."""
    known = _unit_column_rules().known_tokens - {"in"}
    header = col.original or col.name
    toks = _NAME_TOKEN_RE.findall(header)
    return header.strip().lower() in known or any(
        tok.lower() in known and (len(tok) > 1 or not tok.isalpha() or (idx > 0 and tok.islower()))
        for idx, tok in enumerate(toks)
    )


def _resolve_scale_and_unit(
    col: ColumnMeta,
    rel: _Relation,
    req_unit: str,
    answer_type: str,
    *,
    wide_group_unit: str = "",
    has_mixed_row_units: bool = False,
) -> tuple[float, str, str, str]:
    """Returns `(unit_scale, display_unit, value_scale, error_reason)` from verified D3 facts + D1 `req_unit`."""
    ufact = _unit_fact_for_col(rel.facts, col.name)
    if ufact is not None:
        if not _is_verified_map(ufact):
            return 1.0, "", "", "unverified_unit_fact"
        if ufact.get("unit") == "varies_by_row":
            return 1.0, "", "", "mixed_row_units"
    val_scale = str(ufact.get("scale") or "") if ufact is not None else ""
    ufact_u = str(ufact.get("unit") or "").strip() if ufact is not None else ""
    if not ufact_u and (_table_has_varies_by_row_units(rel.facts) or has_mixed_row_units):
        return 1.0, "", val_scale, "mixed_row_units"
    col_u = ufact_u or wide_group_unit
    if not col_u and not val_scale and _names_a_unit(col):
        # The name says a unit that D3 did not verify (review of ctdd/d4-3, 29.11.2026).
        return 1.0, "", val_scale, "unverified_unit_fact"

    if val_scale == "0_1":
        if req_unit and req_unit != "%":
            return 1.0, "", val_scale, "unit_mismatch"
        if req_unit == "%" or answer_type == "percentage" or col_u == "%":
            return 100.0, "%", val_scale, ""
    if val_scale == "0_100":
        if req_unit and req_unit != "%":
            return 1.0, "", val_scale, "unit_mismatch"
        return 1.0, "%", val_scale, ""
    if req_unit:
        if not col_u:
            return 1.0, "", val_scale, "unverified_unit_fact"
        conv = _unit_conversion(col_u, req_unit)
        if conv is None:
            return 1.0, "", val_scale, "unit_mismatch"
        return conv[0], conv[1], val_scale, ""
    return 1.0, col_u, val_scale, ""


# What D4 chose, recorded only while run_plan_sql runs (D4Outcome.chosen): the parts it compiled with their frames, and
# the frame of the part being compiled.
_CHOSEN: ContextVar[list[tuple[Part, dict[str, object]]] | None] = ContextVar("d4_chosen", default=None)
_FRAME: ContextVar[dict[str, object] | None] = ContextVar("d4_frame", default=None)
# The column the last date predicate queried, while a frame records.
_QUERIED: ContextVar[str | None] = ContextVar("d4_queried", default=None)


def _note(key: str, value: object) -> None:
    """Records one choice of the part being compiled; nothing outside run_plan_sql."""
    frame = _FRAME.get()
    if frame is None:
        return
    if key == "filters":
        frame["filters"].append(value)
    else:
        frame[key] = value


def _note_filter(column: str | None, flt: Filter, value: object, *, date: bool) -> None:
    _note("filters", {"column": column, "comparator": flt.comparator, "value": value, "polarity": flt.polarity,
                      "date": date})


def _note_queried(column: str | None) -> None:
    """The column a date predicate queries, for the filter its caller records; nothing outside a frame."""
    if _FRAME.get() is not None:
        _QUERIED.set(column)


def _noted_filters() -> int:
    frame = _FRAME.get()
    return len(frame["filters"]) if frame is not None else 0


def _note_branch(start: int, branch: str) -> None:
    """Labels the filters recorded since `start` with the branch of a change they belong to."""
    frame = _FRAME.get()
    if frame is not None:
        for item in frame["filters"][start:]:
            item["branch"] = branch


def _compile_single_part(
    reading: Understanding,
    part: Part,
    part_bindings: Sequence[Binding],
    session: SqlSession,
    shape: ShapeNotesLike,
    lexicon: Lexicon,
    cfg: PlanSqlConfig,
) -> tuple[CompiledPlan | None, str]:
    chosen = _CHOSEN.get()
    if chosen is None:
        return _compile_one_part(reading, part, part_bindings, session, shape, lexicon, cfg)
    frame: dict[str, object] = {"op": part.op, "table": None, "measure_column": None, "measure_columns": None,
                                "entity_column": None, "filters": []}
    chosen.append((part, frame))
    token = _FRAME.set(frame)
    try:
        return _compile_one_part(reading, part, part_bindings, session, shape, lexicon, cfg)
    finally:
        _FRAME.reset(token)


def _compile_one_part(
    reading: Understanding,
    part: Part,
    part_bindings: Sequence[Binding],
    session: SqlSession,
    shape: ShapeNotesLike,
    lexicon: Lexicon,
    cfg: PlanSqlConfig,
) -> tuple[CompiledPlan | None, str]:
    q_type = classify_question_type(reading)
    if part.op == "COUNT" and shape.gtfs:
        gtfs_sql, gtfs_err = _try_compile_gtfs_count(part, part_bindings, session, shape, lexicon)
        if gtfs_sql is not None:
            return CompiledPlan(
                sql=gtfs_sql,
                question_type=q_type,
                answer_type=reading.answer_type,
                op="COUNT",
                decimals=reading.decimals,
                cte_sql=gtfs_sql,
            ), ""
        if gtfs_err != "non_gtfs_trip_query":
            return None, gtfs_err

    relations = _build_relations(session, shape)
    rel, rel_err = _resolve_relation(part, part_bindings, relations, lexicon)
    if rel is None:
        return None, rel_err
    _note("table", rel.sql_name)
    srules = _shape_lexicon_rules()
    if any(
        not _is_verified_attr(gf)
        and (
            rel.sql_name.lower() == srules.trips_stem
            or rel.sql_name.lower().endswith(srules.trips_table_suffix)
            or rel.original_name.lower() == srules.trips_original_name
            or rel.sql_name.lower() in {
                str(getattr(gf, "calendar_table", "") or "").lower(),
                str(getattr(gf, "calendar_dates_table", "") or "").lower(),
                str(getattr(gf, "active_services_view", "") or "").lower(),
                str(getattr(gf, "trips_view", "") or "").lower(),
            } - {""}
        )
        for gf in shape.gtfs
    ):
        return None, "unverified_gtfs_facts"
    if rel.facts is None:
        return None, (
            "truncated_shape_facts" if bool(getattr(shape, "truncated", False)) else "missing_table_shape_facts"
        )
    if not _is_verified_attr(rel.facts):
        return None, "unverified_table_facts"
    if (
        "_block" in rel.col_map()
        or bool(rel.facts.block_values)
    ) and not _is_verified_attr(rel.facts, "blocks_verified"):
        return None, "unverified_blocks"

    where_clauses, eq_pinned_cols, year_override, flt_err = _compile_part_filters(
        rel, part, part_bindings, lexicon, session,
    )
    if flt_err:
        return None, flt_err

    if part.op == "COUNT":
        cnt_sql, cnt_err = _compile_count_sql(rel, rel.facts, part, where_clauses, eq_pinned_cols)
        if cnt_sql is None:
            return None, cnt_err
        return CompiledPlan(
            sql=cnt_sql,
            question_type=q_type,
            answer_type=reading.answer_type,
            op="COUNT",
            decimals=reading.decimals,
            cte_sql=cnt_sql,
        ), ""

    clean_meas, req_unit, has_sum, is_pure_sum = _clean_measure_and_unit(
        part.measure, lexicon, part_unit=str(getattr(part, "unit", "") or ""),
    )
    has_mixed_u = _check_row_unit_columns(rel)
    ind_val_sets = _bound_indicator_value_stem_sets(rel, part, part_bindings, _unit_stem_vocab(lexicon))

    if part.op == "CHANGE":
        return _compile_single_change(
            reading, rel, part, where_clauses, eq_pinned_cols, clean_meas, req_unit, has_sum, is_pure_sum,
            session, lexicon, has_mixed_u=has_mixed_u, ind_val_sets=ind_val_sets,
        )

    if part.op == "SHARE":
        return _compile_single_share(
            reading, rel, part, part_bindings, where_clauses, eq_pinned_cols, clean_meas, req_unit,
            session, shape, lexicon, cfg, has_mixed_u=has_mixed_u, ind_val_sets=ind_val_sets,
        )

    if part.op == "LIST":
        tr_err = _check_unpinned_total_rows(rel.facts, eq_pinned_cols)
        if tr_err:
            return None, tr_err
        target_col, ent_err = _resolve_measure_column(
            rel, clean_meas, "", False, raw_measure=part.measure, lexicon=lexicon, part=part,
        )
        if target_col is not None:
            _note("measure_column", target_col.name)
        else:
            target_col, ent_err = _resolve_entity_column(rel, part.entity, part.entity_column)
            if target_col is not None:
                _note("entity_column", target_col.name)
        if target_col is None:
            return None, ent_err
        item_guards, item_err = _compile_target_col_null_guards(rel.facts, target_col)
        if item_err:
            return None, item_err
        q_item = quote_ident(target_col.name)
        all_where = [
            *where_clauses,
            *_exclude_total_rows_clauses(rel.facts, eq_pinned_cols, nonnull_col=target_col.name),
            *item_guards,
        ]
        sql = (
            f"SELECT DISTINCT {q_item} AS item FROM {quote_ident(rel.sql_name)} "
            f"WHERE {' AND '.join(dict.fromkeys(all_where))} "
            f"ORDER BY {q_item} ASC LIMIT {cfg.max_list_rows + 1}"
        )
        return CompiledPlan(
            sql=sql,
            question_type=q_type,
            answer_type=reading.answer_type,
            op="LIST",
            decimals=reading.decimals,
        ), ""

    m_col, m_err = _resolve_measure_column(
        rel,
        clean_meas,
        req_unit,
        has_sum,
        raw_measure=part.measure,
        is_pure_sum=is_pure_sum,
        entity_text=part.entity,
        year_override=year_override,
        wide_unit=req_unit,
        ind_val_sets=ind_val_sets,
        lexicon=lexicon,
        part=part,
    )
    if m_col is None:
        return None, m_err
    _note("measure_column", m_col.name)

    used_wide_yr = bool(year_override and rel.facts is not None and rel.facts.wide_year_groups)
    wide_grp_u = m_col.unit if used_wide_yr else ""
    raw_matched_exact = _raw_matches_col_exact(part.measure, m_col)
    eff_req_unit = "" if raw_matched_exact else req_unit
    eff_has_sum = False if raw_matched_exact else has_sum
    has_non_eq = len(where_clauses) != len(eq_pinned_cols)

    if part.op == "VALUE":
        u_scale, disp_unit, val_scale, u_err = _resolve_scale_and_unit(
            m_col, rel, eff_req_unit, reading.answer_type,
            wide_group_unit=wide_grp_u,
            has_mixed_row_units=has_mixed_u,
        )
        if u_err:
            return None, u_err
        nm_v = _null_marker_info(rel.facts, m_col.name)
        if nm_v is not None:
            if not _is_verified_map(nm_v):
                return None, "unverified_null_markers"
            if (
                str(nm_v.get("sql_type") or m_col.sql_type) != "TEXT"
                and nm_v.get("documented_in_source", False) is not True
            ):
                return None, "undocumented_numeric_sentinel"
        val_where = list(where_clauses)
        if eff_has_sum:
            tot_preds, tot_err = _verified_total_row_preds(
                rel.facts, eq_pinned_cols, has_non_eq_filters=has_non_eq,
            )
            if tot_err:
                return None, tot_err
            val_where.extend(tot_preds)
        else:
            tr_err = _check_unpinned_total_rows(rel.facts, eq_pinned_cols)
            if tr_err:
                return None, tr_err
            val_where.extend(_exclude_total_rows_clauses(rel.facts, eq_pinned_cols))
        val_where = list(dict.fromkeys(val_where))
        sel_cols = (
            f"{quote_ident('_row')}, {quote_ident(m_col.name)} AS val"
            if rel.has_row else f"{quote_ident(m_col.name)} AS val"
        )
        where_sql = f" WHERE {' AND '.join(val_where)}" if val_where else ""
        sql = f"SELECT {sel_cols} FROM {quote_ident(rel.sql_name)}{where_sql}"
        v_num_expr, v_mk_guards, v_num_err = _numeric_col_expr_and_guards(
            m_col, rel.facts, for_agg=False,
        )
        if v_num_err or v_num_expr is None:
            v_cte_sql, v_cte_err = "", v_num_err or "non_numeric_measure_column"
        else:
            v_val_expr = _guarded_scalar_expr(_scale_expr(v_num_expr, u_scale), v_mk_guards)
            v_cte_sql = (
                f"SELECT CASE WHEN COUNT(*) = 1 THEN MAX({v_val_expr}) ELSE NULL END AS val, "
                f"COUNT(*) AS n_rows FROM {quote_ident(rel.sql_name)}{where_sql}"
            )
            v_cte_err = ""
        return CompiledPlan(
            sql=sql,
            question_type=q_type,
            answer_type=reading.answer_type,
            op="VALUE",
            decimals=reading.decimals,
            unit=disp_unit,
            unit_scale=u_scale,
            value_scale=val_scale,
            null_markers=_col_null_markers(rel.facts, m_col.name),
            cte_sql=v_cte_sql,
            cte_err=v_cte_err,
        ), ""

    tr_err = _check_unpinned_total_rows(rel.facts, eq_pinned_cols)
    if tr_err:
        return None, tr_err

    num_expr, mk_guards, num_err = _numeric_col_expr_and_guards(m_col, rel.facts, for_agg=True)
    if num_expr is None:
        return None, num_err

    u_scale, disp_unit, val_scale, u_err = _resolve_scale_and_unit(
        m_col, rel, eff_req_unit, reading.answer_type,
        wide_group_unit=wide_grp_u,
        has_mixed_row_units=has_mixed_u,
    )
    if u_err:
        return None, u_err

    if part.op in ("SUM", "AVG"):
        agg_where = list(dict.fromkeys([
            *where_clauses,
            *_exclude_total_rows_clauses(rel.facts, eq_pinned_cols),
            *mk_guards,
        ]))
        where_sql = f" WHERE {' AND '.join(agg_where)}" if agg_where else ""
        sql = (
            f"SELECT {part.op}({num_expr}) AS val, COUNT(*) AS valid_rows "
            f"FROM {quote_ident(rel.sql_name)}{where_sql}"
        )
        agg_cte = (
            f"SELECT {part.op}({_scale_expr(num_expr, u_scale)}) AS val "
            f"FROM {quote_ident(rel.sql_name)}{where_sql}"
        )
        return CompiledPlan(
            sql=sql,
            question_type=q_type,
            answer_type=reading.answer_type,
            op=part.op,
            decimals=reading.decimals,
            unit=disp_unit,
            unit_scale=u_scale,
            value_scale=val_scale,
            cte_sql=agg_cte,
        ), ""

    if part.op in ("MIN", "MAX"):
        if q_type == "which":
            ent_col, ent_err = _resolve_entity_column(rel, part.entity, part.entity_column)
            if ent_err or ent_col is None or ent_col.name == m_col.name:
                return None, ent_err or "unknown_entity_column"
            _note("entity_column", ent_col.name)
            ent_guards, ent_nm_err = _compile_target_col_null_guards(rel.facts, ent_col)
            if ent_nm_err:
                return None, ent_nm_err
            wh_where = list(dict.fromkeys([
                *where_clauses,
                *_exclude_total_rows_clauses(rel.facts, eq_pinned_cols, nonnull_col=ent_col.name),
                *ent_guards,
                *mk_guards,
            ]))
            direction = "DESC" if part.op == "MAX" else "ASC"
            q_ent = quote_ident(ent_col.name)
            is_row_unique = (
                rel.facts is not None
                and _is_verified_attr(rel.facts, "unique_keys_verified")
                and tuple(k.lower() for k in rel.facts.unique_key_cols) == (ent_col.name.lower(),)
            )
            if is_row_unique and rel.has_row:
                sql = (
                    f"SELECT {quote_ident('_row')}, {q_ent} AS entity, {num_expr} AS val "
                    f"FROM {quote_ident(rel.sql_name)} WHERE {' AND '.join(wh_where)} "
                    f"ORDER BY val {direction}, {q_ent} ASC LIMIT 2"
                )
            else:
                sql = (
                    f"SELECT {q_ent} AS entity, {part.op}({num_expr}) AS val "
                    f"FROM {quote_ident(rel.sql_name)} WHERE {' AND '.join(wh_where)} "
                    f"GROUP BY {q_ent} ORDER BY val {direction}, {q_ent} ASC LIMIT 2"
                )
            return CompiledPlan(
                sql=sql,
                question_type=q_type,
                answer_type=reading.answer_type,
                op=part.op,
                decimals=reading.decimals,
                unit=disp_unit,
                unit_scale=u_scale,
                value_scale=val_scale,
            ), ""

        mm_where = list(dict.fromkeys([
            *where_clauses,
            *_exclude_total_rows_clauses(rel.facts, eq_pinned_cols),
            *mk_guards,
        ]))
        where_sql = f" WHERE {' AND '.join(mm_where)}" if mm_where else ""
        sql = f"SELECT {part.op}({num_expr}) AS val FROM {quote_ident(rel.sql_name)}{where_sql}"
        mm_cte = (
            f"SELECT {part.op}({_scale_expr(num_expr, u_scale)}) AS val "
            f"FROM {quote_ident(rel.sql_name)}{where_sql}"
        )
        return CompiledPlan(
            sql=sql,
            question_type=q_type,
            answer_type=reading.answer_type,
            op=part.op,
            decimals=reading.decimals,
            unit=disp_unit,
            unit_scale=u_scale,
            value_scale=val_scale,
            cte_sql=mm_cte,
        ), ""

    return None, "unsupported_op"


def _scale_expr(expr: str, scale: float) -> str:
    return expr if abs(scale - 1.0) <= 1e-15 else f"({expr} * {_format_num_sql(scale)})"


def _guarded_scalar_expr(scaled_expr: str, guards: Sequence[str]) -> str:
    extra = [g for g in guards if "IS NOT NULL" not in g]
    if not extra:
        return scaled_expr
    return f"CASE WHEN {' AND '.join(extra)} THEN {scaled_expr} ELSE NULL END"


def _is_scoped_verified_total_row(
    tr: TotalRowFactLike,
    eff_eq_pinned: set[str],
    *,
    has_non_eq_filters: bool,
) -> bool:
    req_grp = {tr.group_by.lower()} if tr.group_by else set()
    return (
        _is_verified_total_row(tr)
        and len(tr.values) == 1
        and not has_non_eq_filters
        and (eff_eq_pinned - {tr.column.lower()}) == req_grp
    )


def _verified_total_row_preds(
    facts: TableShapeFactsLike | None,
    eq_pinned_cols: set[str],
    *,
    has_non_eq_filters: bool = False,
) -> tuple[list[str], str]:
    by_col: dict[str, list[TotalRowFactLike]] = {}
    for tr in (facts.total_rows if facts is not None else ()):
        if tr.values and tr.column.lower() not in eq_pinned_cols:
            by_col.setdefault(tr.column.lower(), []).append(tr)
    unpinned_tr_cols = set(by_col)
    preds: list[str] = []
    for col_low, tr_list in by_col.items():
        eff_pinned = eq_pinned_cols - (unpinned_tr_cols - {col_low})
        if any(
            not _is_scoped_verified_total_row(tr, eff_pinned, has_non_eq_filters=has_non_eq_filters)
            for tr in tr_list
        ):
            return [], "unverified_total_row"
        tr0 = tr_list[0]
        preds.append(f"TRIM({quote_ident(tr0.column)}) = {quote_literal(tr0.values[0])}")
    return preds, ""


def _build_two_period_change_cte(
    sql_start: str, sql_end: str, scale_start: float = 1.0, scale_end: float = 1.0,
) -> str:
    s_ref = _scale_expr(f'{quote_ident("p_start")}.{quote_ident("val")}', scale_start)
    e_ref = _scale_expr(f'{quote_ident("p_end")}.{quote_ident("val")}', scale_end)
    return (
        f"WITH {quote_ident('p_start')} AS ({sql_start}), "
        f"{quote_ident('p_end')} AS ({sql_end}) "
        f"SELECT {s_ref} AS v_start, {e_ref} AS v_end, ({e_ref} - {s_ref}) AS abs_diff, "
        f"CASE WHEN {s_ref} IS NULL OR {e_ref} IS NULL OR {s_ref} = 0 THEN NULL "
        f"ELSE (({e_ref} - {s_ref}) * 100.0 / {s_ref}) END AS pct_diff "
        f"FROM {quote_ident('p_start')} CROSS JOIN {quote_ident('p_end')}"
    )


def _build_share_cte(
    sql_part: str, sql_whole: str, scale_part: float = 1.0, scale_whole: float = 1.0,
) -> str:
    p_ref = _scale_expr(f'{quote_ident("p_part")}.{quote_ident("val")}', scale_part)
    w_ref = _scale_expr(f'{quote_ident("p_whole")}.{quote_ident("val")}', scale_whole)
    return (
        f"WITH {quote_ident('p_part')} AS ({sql_part}), "
        f"{quote_ident('p_whole')} AS ({sql_whole}) "
        f"SELECT {p_ref} AS part_val, {w_ref} AS whole_val, "
        f"CASE WHEN {p_ref} IS NULL OR {w_ref} IS NULL OR {w_ref} = 0 THEN NULL "
        f"ELSE ({p_ref} * 100.0 / {w_ref}) END AS share_pct "
        f"FROM {quote_ident('p_part')} CROSS JOIN {quote_ident('p_whole')}"
    )


def _compile_wide_year_change(
    reading: Understanding,
    rel: _Relation,
    groups: Sequence[tuple[str, str, str, str]],
    old_s: str,
    new_s: str,
    where_clauses: list[str],
    eq_pinned_cols: set[str],
    clean_meas: str,
    req_unit: str,
    has_sum: bool,
    *,
    is_pure_sum: bool = False,
    has_mixed_u: bool = False,
    ind_val_sets: Sequence[frozenset[str]] = (),
    lexicon: Lexicon | None = None,
) -> tuple[CompiledPlan | None, str]:
    q_type = classify_question_type(reading)
    facts = rel.facts
    chosen_g, wg_err = _select_wide_year_group(
        rel,
        groups,
        clean_meas,
        req_unit,
        is_pure_sum=is_pure_sum,
        ind_val_sets=ind_val_sets,
        lexicon=lexicon,
    )
    if chosen_g is None:
        return None, wg_err
    chosen_pfx, _, _, grp_unit = chosen_g
    cmap = rel.col_map()
    col_old = _lookup_wide_year_col(cmap, chosen_pfx, old_s)
    col_new = _lookup_wide_year_col(cmap, chosen_pfx, new_s)
    if col_old is None or col_new is None:
        return None, "missing_year_column"
    _note("measure_columns", [col_old.name, col_new.name])
    _note("measure_column", col_new.name)

    sc_o, du_o, vs_o, err_uo = _resolve_scale_and_unit(
        col_old, rel, req_unit, reading.answer_type,
        wide_group_unit=grp_unit, has_mixed_row_units=has_mixed_u,
    )
    sc_n, du_n, vs_n, err_un = _resolve_scale_and_unit(
        col_new, rel, req_unit, reading.answer_type,
        wide_group_unit=grp_unit, has_mixed_row_units=has_mixed_u,
    )
    if err_uo or err_un:
        return None, err_uo or err_un
    rec_a, rec_b, common_u, compat_err = _reconcile_binary_units(du_o, du_n)
    if compat_err:
        return None, compat_err

    e_old, g_old, err_o = _numeric_col_expr_and_guards(col_old, facts)
    e_new, g_new, err_n = _numeric_col_expr_and_guards(col_new, facts)
    if err_o or err_n or e_old is None or e_new is None:
        return None, err_o or err_n or "non_numeric_measure_column"

    s_old = _guarded_scalar_expr(_scale_expr(e_old, sc_o * rec_a), g_old)
    s_new = _guarded_scalar_expr(_scale_expr(e_new, sc_n * rec_b), g_new)
    w_list = list(where_clauses)
    if has_sum:
        tot_preds, tot_err = _verified_total_row_preds(
            facts, eq_pinned_cols, has_non_eq_filters=(len(where_clauses) != len(eq_pinned_cols)),
        )
        if tot_err:
            return None, tot_err
        w_list.extend(tot_preds)
    else:
        tr_err = _check_unpinned_total_rows(facts, eq_pinned_cols)
        if tr_err:
            return None, tr_err
        w_list.extend(_exclude_total_rows_clauses(facts, eq_pinned_cols))
    row_prefix = f"{quote_ident('_row')}, " if rel.has_row else ""
    where_sql = f" WHERE {' AND '.join(w_list)}" if w_list else ""
    sql = (
        f"SELECT {row_prefix}{s_old} AS v_start, {s_new} AS v_end, ({s_new} - {s_old}) AS abs_diff, "
        f"CASE WHEN {s_old} IS NULL OR {s_new} IS NULL OR {s_old} = 0 THEN NULL "
        f"ELSE (({s_new} - {s_old}) * 100.0 / {s_old}) END AS pct_diff "
        f"FROM {quote_ident(rel.sql_name)}{where_sql}"
    )
    return CompiledPlan(
        sql=sql,
        question_type=q_type,
        answer_type=reading.answer_type,
        op="CHANGE",
        decimals=reading.decimals,
        unit=common_u or grp_unit,
        unit_scale=1.0,
        value_scale=vs_n or vs_o,
    ), ""


def _unpinned_temporal_groups(
    rel: _Relation,
    facts: TableShapeFactsLike | None,
    eq_pinned_cols: set[str],
    m_col_name: str,
    cal_period_stems: set[str],
) -> tuple[set[str], dict[str, ColumnMeta], set[str]]:
    cmap = rel.col_map()
    skip_names = {"_row", "_block", m_col_name}
    time_only: set[str] = set()
    iso_to_raw: dict[str, str] = {}
    eff_pinned = set(eq_pinned_cols) | {c_p[:-4] for c_p in eq_pinned_cols if c_p.endswith("_iso")}
    groups: set[str] = {
        f"split:{idx}" for idx, _ in enumerate(facts.split_date_cols if facts is not None else ())
    }
    eff_p_cands: dict[str, ColumnMeta] = {}
    verified_df_cols: set[str] = set()
    for d in (facts.date_formats if facts is not None else ()):
        raw_low = str(d.get("column") or "").lower()
        d_pat = str(d.get("pattern") or "")
        if d_pat in ("HMS_TIME", "GTFS_OVER_24H_TIME"):
            time_only.add(raw_low)
            continue
        iso_low = str(d.get("iso_column") or "").lower()
        if iso_low:
            iso_to_raw[iso_low] = raw_low
            if iso_low in eq_pinned_cols:
                eff_pinned.add(raw_low)
        is_ver_df = (
            _is_verified_map(d)
            and d.get("all_match", False) is True
            and d_pat not in ("", "MIXED", "AMBIGUOUS_SLASH", "DMY_DATETIME")
        )
        if is_ver_df:
            verified_df_cols.add(raw_low)
        if raw_low in cmap and cmap[raw_low].name not in skip_names and raw_low not in eff_pinned:
            groups.add(raw_low)
            if is_ver_df:
                target_low = iso_low if iso_low in cmap else raw_low
                eff_p_cands[target_low] = cmap[target_low]
    split_members = {gc.lower() for grp in (facts.split_date_cols if facts is not None else ()) for gc in grp}
    for c in rel.columns:
        c_low = c.name.lower()
        base_low = c_low[:-4] if c_low.endswith("_iso") and c_low[:-4] in cmap else c_low
        canon_low = iso_to_raw.get(c_low, base_low)
        if (
            c.name in skip_names
            or c_low.endswith("_sec")
            or c_low in time_only
            or c_low in split_members
            or canon_low in eff_pinned
        ):
            continue
        if c.unit in ISO_DATE_UNITS or bool((set(_stems(c.name)) | set(_stems(c.original))) & cal_period_stems):
            groups.add(canon_low)
    return groups, eff_p_cands, verified_df_cols


def _compile_single_change(
    reading: Understanding,
    rel: _Relation,
    part: Part,
    where_clauses: list[str],
    eq_pinned_cols: set[str],
    clean_meas: str,
    req_unit: str,
    has_sum: bool,
    is_pure_sum: bool,
    session: SqlSession,
    lexicon: Lexicon,
    *,
    has_mixed_u: bool = False,
    ind_val_sets: Sequence[frozenset[str]] = (),
) -> tuple[CompiledPlan | None, str]:
    q_type = classify_question_type(reading)
    old_s, new_s = part.old.strip(), part.new.strip()
    if not old_s or not new_s:
        return None, "missing_change_bounds"

    facts = rel.facts
    is_yr_pair = _YEAR_ONLY_RE.fullmatch(old_s) is not None and _YEAR_ONLY_RE.fullmatch(new_s) is not None
    if facts is not None and facts.wide_year_groups and is_yr_pair:
        if not _is_verified_attr(facts, "wide_years_verified"):
            return None, "unverified_wide_years"
        return _compile_wide_year_change(
            reading, rel, facts.wide_year_groups, old_s, new_s,
            where_clauses, eq_pinned_cols, clean_meas, req_unit, has_sum,
            is_pure_sum=is_pure_sum, has_mixed_u=has_mixed_u,
            ind_val_sets=ind_val_sets, lexicon=lexicon,
        )

    m_col, m_err = _resolve_measure_column(
        rel,
        clean_meas,
        req_unit,
        has_sum,
        raw_measure=part.measure,
        is_pure_sum=is_pure_sum,
        entity_text=part.entity,
        ind_val_sets=ind_val_sets,
        lexicon=lexicon,
        part=part,
    )
    if m_col is None:
        return None, m_err or "unknown_measure_column"
    _note("measure_column", m_col.name)
    raw_matched_exact = _raw_matches_col_exact(part.measure, m_col)
    eff_req_unit = "" if raw_matched_exact else req_unit
    eff_has_sum = False if raw_matched_exact else has_sum
    long_map = getattr(session, "long_tables", None) or {}
    linfo = long_map.get(rel.sql_name)

    u_scale, disp_unit, val_scale, u_err = _resolve_scale_and_unit(
        m_col, rel, eff_req_unit, reading.answer_type, has_mixed_row_units=has_mixed_u,
    )
    if u_err:
        return None, u_err
    num_expr, mk_guards, num_err = _numeric_col_expr_and_guards(m_col, facts)
    if num_err or num_expr is None:
        return None, num_err or "non_numeric_measure_column"
    scaled_expr = _guarded_scalar_expr(_scale_expr(num_expr, u_scale), mk_guards)

    cmap = rel.col_map()
    year_period_stems = (
        {s for phr in (*lexicon.phrases["periods"]["year"], *lexicon.date_words) for s in _stems(phr)}
        | _shape_lexicon_rules().period_col_stems
    )
    cal_period_stems = year_period_stems - set(_stems("time"))
    t_groups, eff_p_cands, verified_df_cols = _unpinned_temporal_groups(
        rel, facts, eq_pinned_cols, m_col.name, cal_period_stems,
    )
    if len(t_groups) != 1:
        return None, "ambiguous_change_period_column"

    period_col: ColumnMeta | None = None
    k_col = (
        cmap.get(linfo.key_col.lower())
        if linfo is not None and getattr(linfo, "kind", "year_rows") == "year_rows"
        else None
    )
    if k_col is not None:
        uk_lows = (
            {u.lower() for u in facts.unique_key_cols}
            if facts is not None and _is_verified_attr(facts, "unique_keys_verified")
            else set()
        )
        k_stems = set(_stems(k_col.name)) | set(_stems(k_col.original))
        if k_col.name.lower() in uk_lows and (
            bool(k_stems & year_period_stems) or k_col.name.lower() in verified_df_cols
        ):
            period_col = k_col
    if period_col is None and len(eff_p_cands) == 1:
        period_col = next(iter(eff_p_cands.values()))
    if period_col is None:
        return None, "ambiguous_change_period_column"

    period_wheres: list[tuple[list[str], set[str]]] = []
    for branch, bound_txt in (("old", old_s), ("new", new_s)):
        p_flt = Filter(period_col.name, bound_txt)
        p_b = Binding(1, 1, (Reading(rel.sql_name, period_col.name),))
        noted = _noted_filters()
        p_where, p_eq, _, p_err = _compile_part_filters(
            rel, Part("VALUE", clean_meas, part.entity, filters=(p_flt,)), (p_b,), lexicon, session,
        )
        _note_branch(noted, branch)
        if p_err or not p_where:
            return None, p_err or "unparsed_date_filter"
        period_wheres.append((p_where, p_eq))

    p_low = period_col.name.lower()
    both_p_eq = all(len(pw) == 1 and pq == {p_low} for pw, pq in period_wheres)
    has_non_eq_chg = (len(where_clauses) != len(eq_pinned_cols)) or not both_p_eq
    eq_with_period = eq_pinned_cols | {p_low}
    base_w = list(where_clauses)
    if eff_has_sum:
        tot_preds, tot_err = _verified_total_row_preds(
            facts, eq_with_period if both_p_eq else eq_pinned_cols, has_non_eq_filters=has_non_eq_chg,
        )
        if tot_err:
            return None, tot_err
        base_w.extend(tot_preds)
    else:
        tr_err = _check_unpinned_total_rows(facts, eq_with_period)
        if tr_err:
            return None, tr_err
        base_w.extend(_exclude_total_rows_clauses(facts, eq_with_period))

    branch_sqls = [
        f"SELECT CASE WHEN COUNT(*) = 1 THEN MAX({scaled_expr}) ELSE NULL END AS val, "
        f"COUNT(*) AS n_rows FROM {quote_ident(rel.sql_name)} "
        f"WHERE {' AND '.join(dict.fromkeys([*base_w, *p_where]))}"
        for p_where, _ in period_wheres
    ]

    return CompiledPlan(
        sql=_build_two_period_change_cte(branch_sqls[0], branch_sqls[1]),
        question_type=q_type,
        answer_type=reading.answer_type,
        op="CHANGE",
        decimals=reading.decimals,
        unit=disp_unit,
        unit_scale=1.0,
        value_scale=val_scale,
    ), ""


def _share_stop_stems(lexicon: Lexicon, unit_vocab: set[str]) -> set[str]:
    p_tbl = lexicon.phrases["periods"]
    phrases = (
        *p_tbl["within"],
        *p_tbl["joining"],
        *p_tbl["neutral"],
        *p_tbl["range_and"],
        *lexicon.phrases["ops"]["SHARE"],
        *(phr for items in lexicon.phrases["roles"].values() for phr in items),
    )
    return unit_vocab | {s for phr in phrases for s in _stems(phr)}


def _has_only_allowed_stems(raw_text: str, allowed: set[str]) -> bool:
    if not raw_text.strip():
        return True
    st = set(_stems(raw_text))
    return bool(st) and st <= allowed


def _pinned_filter_stems(
    part: Part, part_bindings: Sequence[Binding], *, skip_idx: int = -1,
) -> set[str]:
    out: set[str] = set()
    for idx, (flt, b) in enumerate(zip(part.filters, part_bindings)):
        if idx != skip_idx and flt.polarity != EXCLUDE and flt.comparator == EQUALS and flt.period is None:
            out.update(_stems(flt.column))
            out.update(_stems(flt.value))
            for vc in b.values:
                out.update(_stems(vc.column))
                out.update(_stems(vc.value))
    return out


def _compile_single_share(
    reading: Understanding,
    rel: _Relation,
    part: Part,
    part_bindings: Sequence[Binding],
    where_clauses: list[str],
    eq_pinned_cols: set[str],
    clean_meas: str,
    req_unit: str,
    session: SqlSession,
    shape: ShapeNotesLike | None,
    lexicon: Lexicon,
    cfg: PlanSqlConfig,
    *,
    has_mixed_u: bool = False,
    ind_val_sets: Sequence[frozenset[str]] = (),
) -> tuple[CompiledPlan | None, str]:
    q_type = classify_question_type(reading)
    m_col, m_err = _resolve_measure_column(
        rel,
        clean_meas,
        req_unit,
        False,
        raw_measure=part.measure,
        entity_text=part.entity,
        ind_val_sets=ind_val_sets,
        lexicon=lexicon,
        part=part,
    )
    if m_err or m_col is None:
        return None, m_err or "unknown_measure_column"
    _note("measure_column", m_col.name)
    raw_matched_exact = _raw_matches_col_exact(part.measure, m_col)
    eff_req_unit = "" if raw_matched_exact else req_unit
    facts = rel.facts
    has_non_eq = len(where_clauses) != len(eq_pinned_cols)

    tr_cands: list[tuple[TotalRowFactLike, int]] = []
    unverified_tr_hit = False
    for tr in (facts.total_rows if facts is not None else ()):
        if not tr.values:
            continue
        match_idxs = [
            idx for idx, (flt, b) in enumerate(zip(part.filters, part_bindings))
            if flt.polarity != EXCLUDE
            and flt.comparator == EQUALS
            and flt.period is None
            and b.column_status == BOUND
            and b.readings[0].column.lower() == tr.column.lower()
        ]
        if len(match_idxs) == 1:
            if _is_scoped_verified_total_row(tr, eq_pinned_cols, has_non_eq_filters=has_non_eq):
                tr_cands.append((tr, match_idxs[0]))
            else:
                unverified_tr_hit = True

    tc_cands: list[TotalColumnFactLike] = []
    unverified_tc_hit = False
    for tc in (facts.total_columns if facts is not None else ()):
        if m_col.name.lower() in {c.lower() for c in tc.components} and tc.column.lower() in rel.col_map():
            if _is_verified_total_col(tc):
                tc_cands.append(tc)
            else:
                unverified_tc_hit = True

    if (len(tr_cands) + len(tc_cands)) != 1:
        if (len(tr_cands) + len(tc_cands)) == 0:
            if unverified_tc_hit:
                return None, "unverified_total_column"
            if unverified_tr_hit:
                return None, "unverified_total_row"
        return None, "ambiguous_share_denominator"

    u_vocab = _unit_stem_vocab(lexicon)
    stop_stems = _share_stop_stems(lexicon, u_vocab)
    tot_stems = _shape_lexicon_rules().share_total_stems | {
        s for phr in lexicon.phrases["ops"]["SUM"] for s in _stems(phr)
    }

    if tr_cands:
        tr, pos = tr_cands[0]
        tot_val = tr.values[0]
        pos_flt, pos_b = part.filters[pos], part_bindings[pos]
        tr_ctx = (
            stop_stems
            | _pinned_filter_stems(part, part_bindings, skip_idx=pos)
            | {
                s
                for txt in (
                    part.measure, m_col.name, m_col.original, part.entity,
                    rel.sql_name, rel.original_name, rel.sheet_name,
                )
                for s in _stems(txt)
            }
        )
        part_allow = tr_ctx | {
            s
            for txt in (pos_flt.column, pos_flt.value, *(v.value for v in pos_b.values))
            for s in _stems(txt)
        }
        whole_allow = tr_ctx | tot_stems | set(_stems(tot_val)) | set(_stems(tr.column))
        if not _has_only_allowed_stems(part.part, part_allow) or not _has_only_allowed_stems(part.whole, whole_allow):
            return None, "ambiguous_share_denominator"
        w_filters = list(part.filters)
        w_filters[pos] = Filter(tr.column, tot_val)
        w_bindings = list(part_bindings)
        w_bindings[pos] = Binding(
            1, pos + 1,
            (Reading(rel.sql_name, tr.column),),
            (Candidate(rel.sql_name, tr.column, tot_val),),
            BOUND,
        )
        p_part = Part("VALUE", part.measure, part.entity, part.source, part.table, part.filters)
        p_whole = Part("VALUE", part.measure, part.entity, part.source, part.table, tuple(w_filters))
        s_part, _, err_1 = _compile_scalar_branch_sql(p_part, part_bindings, session, shape, lexicon, cfg)
        s_whole, _, err_2 = _compile_scalar_branch_sql(p_whole, w_bindings, session, shape, lexicon, cfg)
        if err_1 or err_2 or s_part is None or s_whole is None:
            return None, err_1 or err_2 or "ambiguous_share_denominator"
        return CompiledPlan(
            sql=_build_share_cte(s_part, s_whole),
            question_type=q_type,
            answer_type=reading.answer_type,
            op="SHARE",
            decimals=reading.decimals,
            unit="%",
        ), ""

    tc = tc_cands[0]
    tr_err = _check_unpinned_total_rows(facts, eq_pinned_cols)
    if tr_err:
        return None, tr_err
    tot_col = rel.col_map()[tc.column.lower()]
    tc_ctx = (
        stop_stems
        | _pinned_filter_stems(part, part_bindings)
        | {s for txt in (part.entity, rel.sql_name, rel.original_name, rel.sheet_name) for s in _stems(txt)}
    )
    tc_part_allow = tc_ctx | {s for txt in (part.measure, m_col.name, m_col.original) for s in _stems(txt)}
    clean_m_extra = set(_stems(clean_meas)) - set(_stems(m_col.name)) - set(_stems(m_col.original))
    tc_whole_allow = tc_ctx | tot_stems | set(_stems(tot_col.name)) | set(_stems(tot_col.original)) | clean_m_extra
    if (
        not _has_only_allowed_stems(part.part, tc_part_allow)
        or not _has_only_allowed_stems(part.whole, tc_whole_allow)
    ):
        return None, "ambiguous_share_denominator"
    part_req_u = "" if eff_req_unit == "%" else eff_req_unit
    sc_p, du_p, _, err_up = _resolve_scale_and_unit(
        m_col, rel, part_req_u, "decimal", has_mixed_row_units=has_mixed_u,
    )
    sc_w, du_w, _, err_uw = _resolve_scale_and_unit(
        tot_col, rel, "", "decimal", has_mixed_row_units=has_mixed_u,
    )
    if err_up or err_uw:
        return None, err_up or err_uw
    rec_p, rec_w, _, compat_err = _reconcile_binary_units(du_p, du_w)
    if compat_err:
        return None, compat_err
    e_p, g_p, err_p = _numeric_col_expr_and_guards(m_col, facts)
    e_w, g_w, err_w = _numeric_col_expr_and_guards(tot_col, facts)
    if err_p or err_w or e_p is None or e_w is None:
        return None, err_p or err_w or "non_numeric_measure_column"
    sp_e = _guarded_scalar_expr(_scale_expr(e_p, sc_p * rec_p), g_p)
    sw_e = _guarded_scalar_expr(_scale_expr(e_w, sc_w * rec_w), g_w)
    w_all = list(dict.fromkeys([*where_clauses, *_exclude_total_rows_clauses(facts, eq_pinned_cols)]))
    row_pfx = f"{quote_ident('_row')}, " if rel.has_row else ""
    w_sql = f" WHERE {' AND '.join(w_all)}" if w_all else ""
    sql = (
        f"SELECT {row_pfx}{sp_e} AS part_val, {sw_e} AS whole_val, "
        f"CASE WHEN {sp_e} IS NULL OR {sw_e} IS NULL OR {sw_e} = 0 THEN NULL "
        f"ELSE ({sp_e} * 100.0 / {sw_e}) END AS share_pct "
        f"FROM {quote_ident(rel.sql_name)}{w_sql}"
    )
    return CompiledPlan(
        sql=sql,
        question_type=q_type,
        answer_type=reading.answer_type,
        op="SHARE",
        decimals=reading.decimals,
        unit="%",
    ), ""


def _compile_scalar_branch_sql(
    part: Part,
    part_bindings: Sequence[Binding],
    session: SqlSession,
    shape: ShapeNotesLike,
    lexicon: Lexicon,
    cfg: PlanSqlConfig,
    *,
    preferred_answer_type: str = "decimal",
) -> tuple[str | None, str, str]:
    """Compiles a leaf scalar/count `part` into a 1-row SQL subquery `(sql, unit, error_reason)`."""
    if part.depends_on or part.op not in ("COUNT", "VALUE", "SUM", "AVG", "MIN", "MAX"):
        return None, "", "unsupported_cte_branch_op"
    sub_atype = (
        "count" if part.op == "COUNT"
        else ("percentage" if preferred_answer_type == "percentage" else "decimal")
    )
    sub_plan, err = _compile_single_part(
        Understanding((part,), sub_atype), part, part_bindings, session, shape, lexicon, cfg,
    )
    if err or sub_plan is None:
        return None, "", err or "unsupported_cte_branch_op"
    if sub_plan.cte_err or not sub_plan.cte_sql:
        return None, "", sub_plan.cte_err or "non_numeric_measure_column"
    return sub_plan.cte_sql, sub_plan.unit, ""


def _resolve_part_ref(text: str, parts: Sequence[Part], self_idx: int) -> int | None:
    s = text.strip()
    m = _PART_REF_RE.fullmatch(s)
    if m is not None:
        idx = int(m.group(1))
        if 1 <= idx < self_idx and idx in parts[self_idx - 1].depends_on:
            return idx
    wanted = " ".join(s.casefold().split())
    if wanted:
        hits = [
            dep for dep in parts[self_idx - 1].depends_on
            if dep < self_idx and " ".join(parts[dep - 1].entity.casefold().split()) == wanted
        ]
        if len(hits) == 1:
            return hits[0]
    return None


def _apply_terminal_req_unit(
    scale_a: float,
    scale_b: float,
    common_u: str,
    req_unit: str,
    *,
    allow_pct_on_any: bool = False,
) -> tuple[float, float, str, str]:
    if not req_unit or (allow_pct_on_any and req_unit == "%"):
        return scale_a, scale_b, common_u, ""
    if not common_u:
        return 1.0, 1.0, "", "unverified_unit_fact"
    conv = _unit_conversion(common_u, req_unit)
    if conv is None:
        return 1.0, 1.0, "", "unit_mismatch"
    return scale_a * conv[0], scale_b * conv[0], conv[1], ""


def _compile_multi_part(
    reading: Understanding,
    by_part: Mapping[int, Sequence[Binding]],
    session: SqlSession,
    shape: ShapeNotesLike,
    lexicon: Lexicon,
    cfg: PlanSqlConfig,
) -> tuple[CompiledPlan | None, str]:
    q_type = classify_question_type(reading)
    parts = reading.parts
    n = len(parts)

    # 1. Independent multi-part ("pair" / "Give both").
    if all(not p.depends_on for p in parts):
        ctes: list[str] = []
        sels: list[str] = []
        joins: list[str] = []
        p_units: list[str] = []
        for idx, p in enumerate(parts, start=1):
            b_sql, p_unit, err = _compile_scalar_branch_sql(
                p, by_part[idx], session, shape, lexicon, cfg,
                # The part's own type when the program's parts gave it (review 1 of phases 2-3).
                preferred_answer_type=p.answer_type or reading.answer_type,
            )
            if err or b_sql is None:
                return None, err or "unsupported_cte_branch_op"
            alias = f"p{idx}"
            q_al = quote_ident(alias)
            ctes.append(f"{q_al} AS ({b_sql})")
            sels.append(f'{q_al}.{quote_ident("val")} AS val_{idx}')
            joins.append(q_al)
            p_units.append(p_unit)
        sql = f"WITH {', '.join(ctes)} SELECT {', '.join(sels)} FROM {' CROSS JOIN '.join(joins)}"
        uniq_units = {u for u in p_units if u}
        common_pair_u = next(iter(uniq_units)) if len(uniq_units) == 1 and len(set(p_units)) == 1 else ""
        return CompiledPlan(
            sql=sql,
            question_type=q_type,
            answer_type=reading.answer_type,
            op="PAIR",
            decimals=reading.decimals,
            unit=common_pair_u,
            pair_units=tuple(p_units),
        ), ""

    last = parts[-1]
    if any(p.depends_on for p in parts[:-1]):
        return None, "unsupported_multipart_dag"
    _, last_req_u, _, _ = _clean_measure_and_unit(
        last.measure, lexicon, part_unit=str(getattr(last, "unit", "") or ""),
    )

    # 2. Terminal COMPARE ("yes_no").
    if last.op == "COMPARE" and last.compare is not None:
        cmp_spec = last.compare
        lhs_idx = _resolve_part_ref(cmp_spec.lhs, parts, n)
        rhs_idx = _resolve_part_ref(cmp_spec.rhs, parts, n)
        if lhs_idx is None and rhs_idx is None:
            return None, "unresolved_compare_operand"

        branch_map: dict[int, tuple[str, str]] = {}
        for idx in (i for i in (lhs_idx, rhs_idx) if i is not None):
            b_sql, b_u, err = _compile_scalar_branch_sql(
                parts[idx - 1], by_part[idx], session, shape, lexicon, cfg,
            )
            if err or b_sql is None:
                return None, err or "unsupported_cte_branch_op"
            branch_map[idx] = (b_sql, b_u)

        if set(branch_map) != set(range(1, n)):
            return None, "unused_compare_part"

        scale_l, scale_r = 1.0, 1.0
        if lhs_idx is not None and rhs_idx is not None:
            lhs_sql, u_l = branch_map[lhs_idx]
            rhs_sql, u_r = branch_map[rhs_idx]
            scale_l, scale_r, common_u, compat_err = _reconcile_binary_units(u_l, u_r)
            if compat_err:
                return None, compat_err
        elif lhs_idx is not None:
            lhs_sql, common_u = branch_map[lhs_idx]
            num_lit, n_err = _parse_numeric_filter_value(
                cmp_spec.rhs, common_u, lexicon, require_unit_if_nonzero=True,
            )
            if n_err or num_lit is None:
                return None, n_err or "unresolved_compare_operand"
            rhs_sql = f"SELECT {num_lit} AS val"
        else:
            rhs_sql, common_u = branch_map[rhs_idx or 0]
            num_lit, n_err = _parse_numeric_filter_value(
                cmp_spec.lhs, common_u, lexicon, require_unit_if_nonzero=True,
            )
            if n_err or num_lit is None:
                return None, n_err or "unresolved_compare_operand"
            lhs_sql = f"SELECT {num_lit} AS val"

        scale_l, scale_r, common_u, u_err = _apply_terminal_req_unit(scale_l, scale_r, common_u, last_req_u)
        if u_err:
            return None, u_err
        l_ref = _scale_expr(f'{quote_ident("lhs")}.{quote_ident("val")}', scale_l)
        r_ref = _scale_expr(f'{quote_ident("rhs")}.{quote_ident("val")}', scale_r)
        sql = (
            f"WITH {quote_ident('lhs')} AS ({lhs_sql}), {quote_ident('rhs')} AS ({rhs_sql}) "
            f"SELECT {l_ref} AS lhs_val, {r_ref} AS rhs_val, ({l_ref} - {r_ref}) AS diff, "
            f"CASE WHEN {l_ref} IS NULL OR {r_ref} IS NULL THEN NULL "
            f"WHEN {l_ref} {cmp_spec.op} {r_ref} THEN 1 ELSE 0 END AS verdict "
            f"FROM {quote_ident('lhs')} CROSS JOIN {quote_ident('rhs')}"
        )
        return CompiledPlan(
            sql=sql,
            question_type=q_type,
            answer_type=reading.answer_type,
            op="COMPARE",
            decimals=reading.decimals,
            unit=common_u,
            compare_op=cmp_spec.op,
        ), ""

    # 3. Terminal CHANGE or SHARE across 2 earlier parts.
    if last.op in ("CHANGE", "SHARE") and n == 3:
        first_txt = last.old if last.op == "CHANGE" else last.part
        second_txt = last.new if last.op == "CHANGE" else last.whole
        idx_a = _resolve_part_ref(first_txt, parts, n)
        idx_b = _resolve_part_ref(second_txt, parts, n)
        if idx_a is None or idx_b is None or idx_a == idx_b or {idx_a, idx_b} != {1, 2}:
            return None, "unresolved_multipart_operands"
        s_a, u_a, err_a = _compile_scalar_branch_sql(
            parts[idx_a - 1], by_part[idx_a], session, shape, lexicon, cfg,
        )
        s_b, u_b, err_b = _compile_scalar_branch_sql(
            parts[idx_b - 1], by_part[idx_b], session, shape, lexicon, cfg,
        )
        if err_a or err_b or s_a is None or s_b is None:
            return None, err_a or err_b or "unsupported_cte_branch_op"
        scale_a, scale_b, common_u, compat_err = _reconcile_binary_units(u_a, u_b)
        if compat_err:
            return None, compat_err
        if last.op == "CHANGE":
            scale_a, scale_b, common_u, u_err = _apply_terminal_req_unit(
                scale_a, scale_b, common_u, last_req_u, allow_pct_on_any=True,
            )
            if u_err:
                return None, u_err
            return CompiledPlan(
                sql=_build_two_period_change_cte(s_a, s_b, scale_a, scale_b),
                question_type=q_type,
                answer_type=reading.answer_type,
                op="CHANGE",
                decimals=reading.decimals,
                unit=common_u,
            ), ""
        if last_req_u and last_req_u != "%":
            return None, "unit_mismatch"
        return CompiledPlan(
            sql=_build_share_cte(s_a, s_b, scale_a, scale_b),
            question_type=q_type,
            answer_type=reading.answer_type,
            op="SHARE",
            decimals=reading.decimals,
            unit="%",
        ), ""

    return None, "unsupported_multipart_dag"


def _scope_bindings_to_explicit_tables(
    reading: Understanding | None,
    bindings: Sequence[Binding],
    session: SqlSession | None,
    shape: ShapeNotesLike | None,
    lexicon: Lexicon,
) -> tuple[Binding, ...]:
    if reading is None or session is None or not bindings:
        return tuple(bindings)
    relations = _build_relations(session, shape)
    st_by_low = {st.sql_name.lower(): st for st in session.tables}
    st_map = {
        **{
            v_name.lower(): st_by_low[v_name.lower().removesuffix("_wide")]
            for v_name, _, _ in session.helper_views
            if v_name.lower().removesuffix("_wide") in st_by_low
        },
        **st_by_low,
    }
    explicit_st: dict[int, SessionTable] = {}
    for p_idx, part in enumerate(reading.parts, start=1):
        if part.table:
            rel, _ = _resolve_relation(
                Part(part.op, part.measure, part.entity, part.source, part.table), (), relations,
            )
            if rel is not None and rel.sql_name.lower() in st_map:
                explicit_st[p_idx] = st_map[rel.sql_name.lower()]
    if not explicit_st:
        return tuple(bindings)
    rebound_by_pf: dict[tuple[int, int], Binding] = {}
    for p_idx, st in explicit_st.items():
        t_low = st.sql_name.lower()
        part_bs = [b for b in bindings if b.part == p_idx]
        needs_rebind = len(session.tables) > 1 and any(
            any(r.table.lower() != t_low for r in b.readings)
            or any(v.table.lower() != t_low for v in b.values)
            or any(o.table.lower() != t_low for o in b.other_polarity)
            or (not b.readings and not b.values and b.value_status in (UNKNOWN, "not_sampled"))
            for b in part_bs
        )
        if needs_rebind:
            fresh = bind_understanding(
                Understanding((reading.parts[p_idx - 1],), reading.answer_type, reading.decimals),
                session,
                [st],
                lexicon,
            )
            for fb in fresh:
                rebound_by_pf[(p_idx, fb.filter)] = Binding(
                    p_idx, fb.filter, fb.readings, fb.values, fb.value_status, fb.other_polarity,
                )
    if not rebound_by_pf:
        return tuple(bindings)
    return tuple(rebound_by_pf.get((b.part, b.filter), b) for b in bindings)


def compile_plan(
    reading: Understanding | None,
    bindings: Sequence[Binding] = (),
    marks: Sequence[str] = (),
    *,
    session: SqlSession | None = None,
    shape: ShapeNotesLike | None = None,
    lexicon: Lexicon | None = None,
    cfg: PlanSqlConfig = PlanSqlConfig(),
) -> tuple[CompiledPlan | None, str]:
    """Deterministically compiles `(reading, bindings)` into a `CompiledPlan`, or returns `(None, reason)`."""
    eff_lex = lexicon if lexicon is not None else _default_lexicon()
    eff_bindings = _scope_bindings_to_explicit_tables(reading, bindings, session, shape, eff_lex)
    elig_err = check_plan_eligibility(reading, eff_bindings, marks, shape=shape, cfg=cfg)
    if elig_err is not None or reading is None:
        return None, elig_err or "no_understanding"
    if session is None:
        return None, "no_session"
    if shape is None:
        return None, "missing_shape_facts"

    by_pf = {(b.part, b.filter): b for b in eff_bindings}
    by_part = {
        p_idx: tuple(by_pf[(p_idx, f_idx)] for f_idx in range(1, len(part.filters) + 1))
        for p_idx, part in enumerate(reading.parts, start=1)
    }

    token = _AGREE.set(_AgreeContext(AgreementRules(allow_unshared=cfg.allow_unshared_choice),
                                     reading.answer_type if len(reading.parts) == 1 else ""))
    try:
        if len(reading.parts) == 1:
            return _compile_single_part(reading, reading.parts[0], by_part[1], session, shape, eff_lex, cfg)
        return _compile_multi_part(reading, by_part, session, shape, eff_lex, cfg)
    finally:
        _AGREE.reset(token)


def _fmt_plan_val(val: float, decimals: int | None, unit: str = "") -> str:
    if decimals is not None:
        num_s = f"{val:.{decimals}f}"
    elif val.is_integer():
        num_s = str(int(round(val)))
    else:
        num_s = f"{val:.6g}"
    if unit == "%":
        return f"{num_s}%"
    return f"{num_s} {unit}" if unit else num_s


def _push_allowed(
    out: list[tuple[float, int, bool]],
    val: float,
    decimals: int | None,
    *,
    is_pct: bool = False,
) -> None:
    prec = 0 if val.is_integer() else 6
    out.append((val, prec, is_pct))
    out.append((abs(val), prec, is_pct))
    if decimals is not None:
        rv = round(val, decimals)
        out.append((rv, decimals, is_pct))
        out.append((abs(rv), decimals, is_pct))


_EVAL_CMP_FNS = {
    EQUALS: lambda a, b, t: abs(a - b) <= t,
    ">=": lambda a, b, t: a >= b - t,
    "<=": lambda a, b, t: a <= b + t,
    ">": lambda a, b, t: a > b + t,
    "<": lambda a, b, t: a < b - t,
}


def _eval_cmp(op: str, lhs: float, rhs: float) -> bool:
    tol = 1e-12 * max(1.0, abs(lhs), abs(rhs))
    return _EVAL_CMP_FNS[op](lhs, rhs, tol)


def _as_finite_float(raw: object) -> float | None:
    if raw is None or isinstance(raw, bool) or not isinstance(raw, (int, float, str)):
        return None
    try:
        fval = float(raw)
    except ValueError:
        return None
    return fval if math.isfinite(fval) else None


def _matches_null_marker(raw: object, markers: Sequence[str]) -> bool:
    if not markers or raw is None:
        return False
    s_raw = str(raw).strip().casefold()
    f_raw = _as_finite_float(raw)
    for mk in markers:
        if s_raw == mk.strip().casefold():
            return True
        f_mk = _as_finite_float(mk)
        if f_raw is not None and f_mk is not None and abs(f_raw - f_mk) <= 1e-12 * max(1.0, abs(f_raw)):
            return True
    return False


def execute_compiled_plan(
    plan: CompiledPlan,
    session: SqlSession,
    *,
    cfg: PlanSqlConfig = PlanSqlConfig(),
) -> tuple[ExecutedPlan | None, str]:
    """Executes `plan.sql` on `session`, validates post-check invariants, and formats facts for `answer_only`."""
    res = session.execute(plan.sql)
    if not res.ok:
        return None, f"sql_{res.error_code or 'error'}"
    if not res.rows:
        return None, "zero_rows"

    allowed: list[tuple[float, int, bool]] = []
    for row in res.rows:
        for cell in row:
            if not isinstance(cell, bool) and isinstance(cell, (int, float)) and math.isfinite(float(cell)):
                allowed.append((float(cell), 0 if isinstance(cell, int) else 6, False))

    dec = plan.decimals
    unit = plan.unit
    values: dict[str, object] = {}
    summary = ""

    if plan.op == "LIST":
        if res.truncated or len(res.rows) > cfg.max_list_rows:
            return None, "list_too_many_rows"
        items: list[str] = []
        for row in res.rows:
            s_it = str(row[0]).strip() if row[0] is not None else ""
            if not s_it:
                return None, "null_result"
            items.append(s_it)
        values = {"items": tuple(items), "count": len(items)}
        _push_allowed(allowed, float(len(items)), 0)
        summary = f"items ({len(items)}): {', '.join(items)}"

    elif plan.question_type == "which":
        r0 = dict(zip(res.columns, res.rows[0]))
        ent_raw = r0.get("entity")
        f0 = _as_finite_float(r0.get("val"))
        ent_s = str(ent_raw).strip() if ent_raw is not None else ""
        if not ent_s or f0 is None:
            return None, "null_result"
        v0 = f0 * plan.unit_scale
        if not math.isfinite(v0):
            return None, "numeric_overflow"
        if len(res.rows) >= 2:
            r1 = dict(zip(res.columns, res.rows[1]))
            f1 = _as_finite_float(r1.get("val"))
            if f1 is not None:
                v1 = f1 * plan.unit_scale
                if not math.isfinite(v1):
                    return None, "numeric_overflow"
                if abs(v0 - v1) <= 1e-12 * max(1.0, abs(v0)):
                    return None, "tied_extremum"
        values = {"entity": ent_s, "value": v0}
        _push_allowed(allowed, v0, dec, is_pct=(unit == "%"))
        summary = f"winner = {ent_s}, value = {_fmt_plan_val(v0, dec, unit)}"

    else:
        if len(res.rows) > 1:
            return None, "multiple_rows"
        row_d = dict(zip(res.columns, res.rows[0]))
        if "_row" in row_d and isinstance(row_d["_row"], int) and not isinstance(row_d["_row"], bool):
            values["_row"] = row_d["_row"]

        if plan.op == "COUNT":
            f_cnt = _as_finite_float(row_d.get("val", res.rows[0][0]))
            if f_cnt is None or f_cnt < 0:
                return None, "null_result"
            cnt = int(round(f_cnt))
            values["count"] = cnt
            _push_allowed(allowed, float(cnt), 0)
            summary = f"count = {cnt}"

        elif plan.op == "VALUE" and plan.answer_type in ("text", "date"):
            raw_v = row_d.get("val")
            s_v = str(raw_v).strip() if raw_v is not None else ""
            if not s_v or _matches_null_marker(raw_v, plan.null_markers):
                return None, "null_result"
            values["value"] = s_v
            summary = f"value = {s_v}"

        elif plan.op in ("VALUE", "SUM", "AVG", "MIN", "MAX"):
            raw_v = row_d.get("val")
            f_val = _as_finite_float(raw_v)
            if f_val is None or (plan.op == "VALUE" and _matches_null_marker(raw_v, plan.null_markers)):
                return None, "null_result"
            scaled_v = f_val * plan.unit_scale
            if not math.isfinite(scaled_v):
                return None, "numeric_overflow"
            values["value"] = scaled_v
            if "valid_rows" in row_d and isinstance(row_d["valid_rows"], int):
                values["valid_rows"] = row_d["valid_rows"]
            _push_allowed(allowed, scaled_v, dec, is_pct=(unit == "%"))
            summary = f"value = {_fmt_plan_val(scaled_v, dec, unit)} (exact: {scaled_v!r})"

        elif plan.op == "SHARE":
            p_f = _as_finite_float(row_d.get("part_val"))
            w_f = _as_finite_float(row_d.get("whole_val"))
            if p_f is None or w_f is None:
                return None, "null_result"
            if abs(w_f) <= 1e-15:
                return None, "division_by_zero"
            share_pct = (p_f / w_f) * 100.0
            if not math.isfinite(share_pct):
                return None, "numeric_overflow"
            if share_pct < -1e-9:
                return None, "negative_share"
            if share_pct > 100.0 + 1e-6:
                return None, "share_exceeds_100"
            values.update({"part": p_f, "whole": w_f, "share_pct": share_pct})
            _push_allowed(allowed, p_f, dec)
            _push_allowed(allowed, w_f, dec)
            _push_allowed(allowed, share_pct, dec, is_pct=True)
            summary = (
                f"part = {_fmt_plan_val(p_f, dec)}, whole = {_fmt_plan_val(w_f, dec)}, "
                f"share = {_fmt_plan_val(share_pct, dec, '%')} (exact: {share_pct!r})"
            )

        elif plan.op == "CHANGE":
            s_f = _as_finite_float(row_d.get("v_start"))
            e_f = _as_finite_float(row_d.get("v_end"))
            if s_f is None or e_f is None:
                return None, "null_result"
            v_start = s_f * plan.unit_scale
            v_end = e_f * plan.unit_scale
            abs_diff = v_end - v_start
            if not (math.isfinite(v_start) and math.isfinite(v_end) and math.isfinite(abs_diff)):
                return None, "numeric_overflow"
            if abs(v_start) <= 1e-15:
                return None, "division_by_zero"
            if v_start < 0:
                return None, "negative_base_change"
            pct_diff = (abs_diff / v_start) * 100.0
            ratio_pct = (v_end / v_start) * 100.0
            if not (math.isfinite(pct_diff) and math.isfinite(ratio_pct)):
                return None, "numeric_overflow"
            values.update({
                "v_start": v_start,
                "v_end": v_end,
                "abs_diff": abs_diff,
                "pct_diff": pct_diff,
                "ratio_pct": ratio_pct,
            })
            _push_allowed(allowed, v_start, dec, is_pct=(unit == "%"))
            _push_allowed(allowed, v_end, dec, is_pct=(unit == "%"))
            _push_allowed(allowed, abs_diff, dec, is_pct=(unit == "%"))
            _push_allowed(allowed, pct_diff, dec, is_pct=True)
            _push_allowed(allowed, ratio_pct, dec, is_pct=True)
            pp_part = ""
            if plan.value_scale == "0_100":
                values["pp_diff"] = abs_diff
                pp_part = f", pp_change = {_fmt_plan_val(abs_diff, dec, 'pp')}"
            summary = (
                f"start = {_fmt_plan_val(v_start, dec, unit)}, end = {_fmt_plan_val(v_end, dec, unit)}, "
                f"change = {_fmt_plan_val(abs_diff, dec, unit)}, "
                f"pct_change = {_fmt_plan_val(pct_diff, dec, '%')}{pp_part}"
            )

        elif plan.op == "COMPARE":
            l_f = _as_finite_float(row_d.get("lhs_val"))
            r_f = _as_finite_float(row_d.get("rhs_val"))
            if l_f is None or r_f is None:
                return None, "null_result"
            diff = l_f - r_f
            if not math.isfinite(diff):
                return None, "numeric_overflow"
            verdict_bool = _eval_cmp(plan.compare_op or EQUALS, l_f, r_f)
            verdict_s = "Yes" if verdict_bool else "No"
            values.update({
                "lhs_val": l_f,
                "rhs_val": r_f,
                "diff": diff,
                "verdict": verdict_bool,
                "verdict_text": verdict_s,
            })
            _push_allowed(allowed, l_f, dec, is_pct=(unit == "%"))
            _push_allowed(allowed, r_f, dec, is_pct=(unit == "%"))
            _push_allowed(allowed, diff, dec, is_pct=(unit == "%"))
            summary = (
                f"verdict = {verdict_s}, lhs = {_fmt_plan_val(l_f, dec, unit)}, "
                f"rhs = {_fmt_plan_val(r_f, dec, unit)}, diff = {_fmt_plan_val(diff, dec, unit)}"
            )

        elif plan.op == "PAIR":
            pair_parts: list[str] = []
            for idx_p, (col_name, cell) in enumerate(zip(res.columns, res.rows[0])):
                fv = _as_finite_float(cell)
                if fv is None:
                    return None, "null_result"
                p_u = plan.pair_units[idx_p] if idx_p < len(plan.pair_units) else unit
                out_v: int | float = int(round(fv)) if isinstance(cell, int) else fv
                values[col_name] = out_v
                _push_allowed(allowed, fv, dec, is_pct=(p_u == "%"))
                pair_parts.append(f"{col_name} = {_fmt_plan_val(fv, dec, p_u)}")
            summary = ", ".join(pair_parts)

        else:
            return None, "unsupported_op"

    rendered_tbl = format_sql_result(res)
    facts_text = f"{rendered_tbl}\nVerified plan facts: {summary}"
    return ExecutedPlan(
        sql=plan.sql,
        sql_result=res,
        facts_text=facts_text,
        allowed_numbers=tuple(dict.fromkeys(allowed)),
        values=values,
    ), ""


def _record_and_return(outcome: D4Outcome, stats: D4Stats | None) -> D4Outcome:
    if stats is not None:
        stats.record(outcome)
    return outcome


def run_plan_sql(
    reading: Understanding | None,
    bindings: Sequence[Binding] = (),
    marks: Sequence[str] = (),
    *,
    session: SqlSession | None = None,
    shape: ShapeNotesLike | None = None,
    lexicon: Lexicon | None = None,
    cfg: PlanSqlConfig = PlanSqlConfig(),
    stats: D4Stats | None = None,
) -> D4Outcome:
    """Compiles and executes D4 plan end-to-end, recording telemetry into `stats` when provided, with what it chose
    for each part it compiled (D4Outcome.chosen, for the trace)."""
    found: list[tuple[Part, dict[str, object]]] = []
    token = _CHOSEN.set(found)
    try:
        outcome = _run_plan_sql(reading, bindings, marks, session=session, shape=shape, lexicon=lexicon, cfg=cfg,
                                stats=stats)
    finally:
        _CHOSEN.reset(token)
    return replace(outcome, chosen=tuple(_chosen_item(part, frame, reading) for part, frame in found))


def _chosen_item(part: Part, frame: Mapping[str, object], reading: Understanding | None) -> dict[str, object]:
    """The frame of a compiled part with the part's index in the reading, from 1; None for a part D4 made itself."""
    parts = reading.parts if reading is not None else ()
    index = next((idx for idx, item in enumerate(parts, start=1) if item is part), None)
    if index is None:
        index = next((idx for idx, item in enumerate(parts, start=1) if item == part), None)
    return {"part": index, **frame}


def _run_plan_sql(
    reading: Understanding | None,
    bindings: Sequence[Binding],
    marks: Sequence[str],
    *,
    session: SqlSession | None,
    shape: ShapeNotesLike | None,
    lexicon: Lexicon | None,
    cfg: PlanSqlConfig,
    stats: D4Stats | None,
) -> D4Outcome:
    q_type = classify_question_type(reading)
    plan, compile_err = compile_plan(
        reading, bindings, marks, session=session, shape=shape, lexicon=lexicon, cfg=cfg,
    )
    if plan is None or session is None:
        reason = compile_err or "no_session"
        return _record_and_return(
            D4Outcome(used_d4=False, answer_type=q_type, fallback_reason=reason,
                      detail=fallback_detail(reading, bindings, reason, session=session, shape=shape)),
            stats,
        )

    execution, exec_err = execute_compiled_plan(plan, session, cfg=cfg)
    if execution is None:
        return _record_and_return(
            D4Outcome(used_d4=False, answer_type=plan.question_type, fallback_reason=exec_err, plan=plan),
            stats,
        )

    return _record_and_return(
        D4Outcome(used_d4=True, answer_type=plan.question_type, plan=plan, execution=execution),
        stats,
    )


_SOURCE_REASONS = frozenset({"unknown_source", "unknown_table", "ambiguous_table", "multi_table_join_unsupported"})


def _binding_is_clean(b: Binding | None) -> bool:
    return (
        b is not None
        and b.column_status == BOUND
        and b.value_status in ("", BOUND)
        and (b.value_status != BOUND or len(b.values) == 1)
    )


def fallback_detail(
    reading: Understanding | None,
    bindings: Sequence[Binding],
    reason: str,
    *,
    session: SqlSession | None = None,
    shape: ShapeNotesLike | None = None,
) -> dict[str, object]:
    """What did not link, for the trace (the .19 smoke run, 29.11.2026): the parts of the reading, and per part the
    filters with a period for a period mark, the filters whose binding is not one bound column (with the columns and
    values they were compared with), or the source and table with the tables of the question."""
    if reading is None:
        return {"parts": [], "items": []}
    parts = [{"part": idx, "op": p.op, "measure": p.measure, "entity": p.entity, "source": p.source, "table": p.table}
             for idx, p in enumerate(reading.parts, start=1)]
    by_pf = {(b.part, b.filter): b for b in bindings}
    relations = list(_build_relations(session, shape).values()) if session is not None else []
    items: list[dict[str, object]] = []
    for p_idx, part in enumerate(reading.parts, start=1):
        if reason in _SOURCE_REASONS:
            if part.source or part.table:
                items.append({"part": p_idx, "source": part.source, "table": part.table, "compared": [
                    {"table": r.sql_name, "alias": r.source_alias, "source_id": r.source_id,
                     "file": Path(r.original_file).name, "title": r.title} for r in relations]})
            continue
        for f_idx, flt in enumerate(part.filters, start=1):
            b = by_pf.get((p_idx, f_idx))
            if reason == "period_unread":
                if flt.period is not None:
                    items.append({"part": p_idx, "filter": f_idx, "column": flt.column, "value": flt.value,
                                  "period": [flt.period.start, flt.period.end], "comparator": flt.comparator})
            elif not _binding_is_clean(b):
                items.append({
                    "part": p_idx, "filter": f_idx, "column": flt.column, "value": flt.value,
                    "column_status": b.column_status if b is not None else "missing",
                    "value_status": b.value_status if b is not None else "",
                    "readings": [f"{r.table}.{r.column}" for r in (b.readings if b is not None else ())],
                    "values": [f"{v.table}.{v.column}={v.value}" for v in (b.values if b is not None else ())],
                })
    return {"parts": parts, "items": items}


def _extract_code_field(raw: object) -> str:
    if isinstance(raw, str):
        return raw.strip()
    if isinstance(raw, Sequence) and raw and isinstance(raw[0], str):
        return raw[0].strip()
    return ""


def summarize_d4_run_log(source: Path | str | Iterable[Mapping[str, object]]) -> D4Stats:
    """Aggregates D4 execution vs fallback counts by answer_type and fallback_reason from `run.jsonl` or counters."""
    if isinstance(source, (Path, str)):
        raw_text = Path(source).read_text(encoding="utf-8")
        entries: list[Mapping[str, object]] = [
            json.loads(line) for line in raw_text.splitlines() if line.strip()
        ]
    else:
        entries = list(source)

    stats = D4Stats()
    for entry in entries:
        counters_obj = entry.get("counters") if entry.get("type") == "answer" else entry
        if not isinstance(counters_obj, Mapping) or int(counters_obj.get("d4_evaluated", 0) or 0) <= 0:
            continue
        used = bool(counters_obj.get("d4_executed", 0))
        atype = _extract_code_field(counters_obj.get("d4_answer_type")) or "unknown"
        reason = "" if used else (_extract_code_field(counters_obj.get("d4_fallback_reason")) or "unknown")
        stats.record(D4Outcome(used_d4=used, answer_type=atype, fallback_reason=reason))
    return stats
