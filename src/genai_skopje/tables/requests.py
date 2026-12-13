"""Analysis requests of family F02 (experiment): the closed JSON grammar a model may write in one call, the checks, and
the read-only run that turns each valid request into facts.

The requests come from a model's output, so the grammar is closed: no eval, no SQL, no attribute access, no file or
network access, nothing outside the keys below. Everything is bounded: the number of requests, filters, list sizes,
the length of strings and expressions. Anything outside the grammar is rejected with a reason; the rest still runs.

General for any CSV tables: no column name, date or constant of a data set is known here.
"""

import json
import math
import re
from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time, timezone
from decimal import Decimal
from difflib import get_close_matches

from genai_skopje.tables.base import (
    DateKey, Fact, Row, RowRef, TableLimits, Tables, cell_value, column_kind, column_names, compact_date,
    find_date_key, fmt_number, parse_date, parse_datetime, parse_number, parse_time, round_half_up, row_date,
    normalize_name, row_subkey)
from genai_skopje.tables.expr import ExprError, ExprLimits, evaluate, names_in

__all__ = ["Filter", "Measure", "Top", "Request", "RequestLimits", "parse_requests", "validate", "execute",
           "request_prompt", "OPS", "FUNCTIONS"]

Scalar = str | int | float
OPS = ("=", "!=", "<", "<=", ">", ">=", "in", "between")
FUNCTIONS = ("count", "count_distinct", "sum", "mean", "min", "max")
_NUMERIC = ("int", "float")
_ORDERED = ("int", "float", "date", "datetime", "time")
_ID = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,15}")
_AGGREGATE_KEYS = {"id", "kind", "table", "filters", "group_by", "measure", "per", "top", "missing_as_zero",
                   "decimals", "part"}
_EXPRESSION_KEYS = {"id", "kind", "expr", "decimals", "part"}


@dataclass(frozen=True)
class Filter:
    column: str
    op: str
    # One scalar, or a tuple of scalars for `in` and `between`.
    value: Scalar | tuple[Scalar, ...]


@dataclass(frozen=True)
class Measure:
    fn: str
    column: str | None = None


@dataclass(frozen=True)
class Top:
    n: int
    order: str = "desc"


@dataclass(frozen=True)
class Request:
    id: str
    kind: str
    table: str = ""
    filters: tuple[Filter, ...] = ()
    group_by: tuple[str, ...] = ()
    measure: Measure | None = None
    per: str = "row"
    top: Top | None = None
    missing_as_zero: bool = False
    decimals: int | None = None
    expr: str = ""
    # Which part of the question the request answers (a few words, not required).
    part: str | None = None


@dataclass(frozen=True)
class RequestLimits:
    """Bounds of this module that `TableLimits` does not hold."""
    # Filters of one request.
    max_filters: int = 6
    # Characters of any string in a request (names, values, expression).
    max_text: int = 200
    # Characters of the model's whole reply that are read.
    max_chars: int = 20000
    # Values in one filter list, before the `max_list` check.
    max_values: int = 200
    # `{` positions tried while looking for the JSON object.
    max_tries: int = 50
    # Facts of one grouped request, so that it does not flood a small sheet (top groups first when `top` is given).
    max_group_facts: int = 6


# ---------------------------------------------------------------------------------------------------------- parsing

def _reject_constant(name: str):
    raise ValueError(name)


def _find_object(text: str, rl: RequestLimits) -> dict | None:
    decoder = json.JSONDecoder(parse_constant=_reject_constant)
    for tries, m in enumerate(re.finditer(r"\{", text)):
        if tries >= rl.max_tries:
            return None
        try:
            obj, _ = decoder.raw_decode(text, m.start())
        except (ValueError, RecursionError):
            continue
        if isinstance(obj, dict) and "requests" in obj:
            return obj
    return None


def _text(value: object, what: str, rl: RequestLimits) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{what} must be a non-empty string")
    if len(value) > rl.max_text:
        raise ValueError(f"{what} is longer than {rl.max_text} characters")
    return value


def _scalar(value: object, what: str, rl: RequestLimits) -> Scalar:
    if isinstance(value, bool) or value is None or isinstance(value, (list, dict)):
        raise ValueError(f"{what} must be a string or a number")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{what} must be a finite number")
    if isinstance(value, str) and len(value) > rl.max_text:
        raise ValueError(f"{what} is longer than {rl.max_text} characters")
    return value  # type: ignore[return-value]


def _no_extra(item: Mapping, allowed: Collection[str], what: str) -> None:
    extra = [k for k in item if k not in allowed]
    if extra:
        raise ValueError(f"unknown key in {what}: {', '.join(map(str, sorted(extra, key=str)))}")


def _parse_filter(item: object, rl: RequestLimits) -> Filter:
    if not isinstance(item, dict):
        raise ValueError("a filter must be an object")
    _no_extra(item, {"column", "op", "value"}, "a filter")
    if "value" not in item:
        raise ValueError("a filter needs column, op and value")
    column = _text(item.get("column"), "the filter column", rl)
    op = _text(item.get("op"), "the filter op", rl)
    value = item["value"]
    if isinstance(value, list):
        if len(value) > rl.max_values:
            raise ValueError(f"a filter list holds more than {rl.max_values} values")
        return Filter(column, op, tuple(_scalar(v, "a filter value", rl) for v in value))
    return Filter(column, op, _scalar(value, "the filter value", rl))


def _parse_one(item: object, rl: RequestLimits) -> Request:
    if not isinstance(item, dict):
        raise ValueError("a request must be an object")
    rid = item.get("id")
    if not isinstance(rid, str) or not _ID.fullmatch(rid):
        raise ValueError("the id must be a letter followed by up to 15 letters, digits or underscores")
    kind = item.get("kind")
    if kind not in ("aggregate", "expression"):
        raise ValueError("kind must be \"aggregate\" or \"expression\"")
    decimals = item.get("decimals")
    if decimals is not None and (isinstance(decimals, bool) or not isinstance(decimals, int)):
        raise ValueError("decimals must be a whole number")
    part = None if item.get("part") is None else _text(item["part"], "part", rl)
    if kind == "expression":
        _no_extra(item, _EXPRESSION_KEYS, "an expression")
        return Request(rid, kind, expr=_text(item.get("expr"), "expr", rl), decimals=decimals, part=part)
    _no_extra(item, _AGGREGATE_KEYS, "an aggregate")
    table = _text(item.get("table"), "table", rl)
    filters = item.get("filters", [])
    if not isinstance(filters, list):
        raise ValueError("filters must be a list")
    if len(filters) > rl.max_filters:
        raise ValueError(f"more than {rl.max_filters} filters")
    group_by = item.get("group_by", [])
    if not isinstance(group_by, list) or len(group_by) > rl.max_filters:
        raise ValueError("group_by must be a short list of column names")
    measure_item = item.get("measure")
    if not isinstance(measure_item, dict):
        raise ValueError("measure must be an object with fn and column")
    _no_extra(measure_item, {"fn", "column"}, "the measure")
    column = measure_item.get("column")
    measure = Measure(_text(measure_item.get("fn"), "the measure fn", rl),
                      None if column is None else _text(column, "the measure column", rl))
    per = item.get("per", "row")
    if per not in ("row", "date"):
        raise ValueError("per must be \"row\" or \"date\"")
    top = None
    if item.get("top") is not None:
        top_item = item["top"]
        if not isinstance(top_item, dict):
            raise ValueError("top must be an object with n and order")
        _no_extra(top_item, {"n", "order"}, "top")
        n = top_item.get("n")
        if isinstance(n, bool) or not isinstance(n, int):
            raise ValueError("top n must be a whole number")
        order = top_item.get("order", "desc")
        if order not in ("asc", "desc"):
            raise ValueError("top order must be \"asc\" or \"desc\"")
        top = Top(n, order)
    mz = item.get("missing_as_zero", False)
    if not isinstance(mz, bool):
        raise ValueError("missing_as_zero must be true or false")
    return Request(rid, kind, table, tuple(_parse_filter(f, rl) for f in filters),
                   tuple(_text(g, "a group_by column", rl) for g in group_by), measure, per, top, mz, decimals,
                   part=part)


def parse_requests(text: str, limits: TableLimits = TableLimits(),
                   rl: RequestLimits = RequestLimits()) -> tuple[list[Request], list[str]]:
    """The requests in a model's reply (bare JSON, inside code fences or with text around it: the first balanced
    object with a `requests` list) and the reasons for everything rejected."""
    if not isinstance(text, str):
        return [], ["the reply is not text"]
    if len(text) > rl.max_chars:
        return [], [f"the reply is longer than {rl.max_chars} characters"]
    obj = _find_object(text, rl)
    if obj is None:
        return [], ['no JSON object with a "requests" list found']
    errors = [f"unknown key in the reply: {k}" for k in obj if k != "requests"]
    items = obj["requests"]
    if not isinstance(items, list):
        return [], errors + ['"requests" must be a list']
    requests: list[Request] = []
    seen: set[str] = set()
    for number, item in enumerate(items, start=1):
        label = item["id"] if isinstance(item, dict) and isinstance(item.get("id"), str) else f"#{number}"
        if number > limits.max_requests:
            errors.append(f"{label}: more than {limits.max_requests} requests, left out")
            continue
        try:
            request = _parse_one(item, rl)
        except ValueError as e:
            errors.append(f"{label}: {e}")
            continue
        if request.id in seen:
            errors.append(f"{request.id}: the id is used twice")
            continue
        seen.add(request.id)
        requests.append(request)
    return requests, errors


# ----------------------------------------------------------------------------------------------------- the tables

def _norm(name: str) -> str:
    return normalize_name(name)


class _Ctx:
    """Lookups on the tables, computed once per call."""

    def __init__(self, tables: Tables, limits: TableLimits = TableLimits()):
        self.tables = tables
        self.limits = limits
        self._stems = {_norm(s): s for s in tables.tables}
        self._columns: dict[str, dict[str, str]] = {}
        self._kinds: dict[tuple[str, str], str] = {}
        self._keys: dict[str, DateKey | None] = {}
        self._distinct: dict[tuple[str, str], list[str]] = {}

    def stem(self, name: str) -> str | None:
        return self._stems.get(_norm(name))

    def stems(self) -> list[str]:
        return list(self._stems.values())

    def columns(self, stem: str) -> dict[str, str]:
        if stem not in self._columns:
            self._columns[stem] = {_norm(c): c for c in column_names(self.tables.rows(stem))}
        return self._columns[stem]

    def column(self, stem: str, name: str) -> str | None:
        return self.columns(stem).get(_norm(name))

    def kind(self, stem: str, column: str) -> str:
        if (stem, column) not in self._kinds:
            self._kinds[(stem, column)] = column_kind(self.tables.rows(stem), column, self.limits)
        return self._kinds[(stem, column)]

    def key(self, stem: str) -> DateKey | None:
        if stem not in self._keys:
            self._keys[stem] = find_date_key(self.tables, stem, self.limits)
        return self._keys[stem]

    def distinct(self, stem: str, column: str) -> list[str]:
        if (stem, column) not in self._distinct:
            seen: dict[str, None] = {}
            for row in self.tables.rows(stem):
                value = row.get(column, "").strip()
                if value:
                    seen.setdefault(value)
            self._distinct[(stem, column)] = list(seen)
        return self._distinct[(stem, column)]


# ------------------------------------------------------------------------------------------------------ validation

@dataclass(frozen=True)
class _RFilter:
    column: str
    op: str
    values: tuple
    test: Callable[[str], bool] = field(compare=False)
    desc: str = ""


@dataclass(frozen=True)
class _Plan:
    request: Request
    table: str = ""
    filters: tuple[_RFilter, ...] = ()
    group_by: tuple[str, ...] = ()
    fn: str = ""
    column: str | None = None
    column_kind: str = ""
    names: tuple[str, ...] = ()


def _norm_dt(moment: datetime) -> datetime:
    return moment.astimezone(timezone.utc).replace(tzinfo=None) if moment.tzinfo else moment


def _label(value: object) -> str:
    if value is None:
        return "(empty)"
    if isinstance(value, (date, datetime)):
        return value.isoformat()
    if isinstance(value, float):
        return fmt_number(value)
    return str(value)


def _close(wanted: str, options: Sequence[str], limit: int, what: str, limits: TableLimits) -> str:
    near = get_close_matches(wanted, list(options)[:limits.max_close_candidates], n=limits.close_matches,
                             cutoff=limits.close_cutoff)
    shown = near or list(options)[:limit]
    return f"; {what}: {', '.join(shown)}" if shown else ""


def _convert(kind: str, value: Scalar, ctx: _Ctx, stem: str, column: str) -> object:
    """The value typed for the column's kind; ValueError with the reason."""
    if kind in _NUMERIC:
        number = value if not isinstance(value, str) else parse_number(value.strip())
        if number is None:
            raise ValueError(f"'{value}' is not a number, but {column} is numeric")
        return number
    text = value if isinstance(value, str) else str(value)
    text = text.strip()
    if kind == "date":
        moment = parse_date(text) or compact_date(text, ctx.limits)
        if moment is None:
            raise ValueError(f"'{value}' is not a date (YYYY-MM-DD), but {column} holds dates")
        return moment
    if kind == "datetime":
        moment = parse_datetime(text)
        if moment is not None:
            return _norm_dt(moment)
        day = parse_date(text)
        if day is None:
            raise ValueError(f"'{value}' is not a date or a date-time, but {column} holds date-times")
        return day
    if kind == "time":
        clock = parse_time(text)
        if clock is None:
            raise ValueError(f"'{value}' is not a time (HH:MM), but {column} holds times")
        return clock
    options = ctx.distinct(stem, column)
    if text in options:
        return text
    folded = {o.casefold(): o for o in reversed(options)}
    if text.casefold() in folded:
        return folded[text.casefold()]
    raise ValueError(f"'{value}' does not exist in {column}"
                     + _close(text, options, ctx.limits.close_matches, "close values", ctx.limits))


def _order(value: object) -> object:
    """A date and a date-time of a date-time column compared with each other: the date is its midnight."""
    if isinstance(value, date) and not isinstance(value, datetime):
        return datetime.combine(value, time())
    return value


def _cell_key(cell: object, bound: object) -> object:
    """The cell as it is compared with `bound`: a date-time cell against a plain date compares its date part."""
    if isinstance(cell, datetime):
        cell = _norm_dt(cell)
        return cell.date() if isinstance(bound, date) and not isinstance(bound, datetime) else cell
    return cell


def _make_test(kind: str, op: str, values: tuple) -> Callable[[str], bool]:
    def test(raw: str) -> bool:
        cell = cell_value(raw, kind)
        if cell is None:
            return False
        if op in ("=", "in"):
            return any(_cell_key(cell, v) == v for v in values)
        if op == "!=":
            return _cell_key(cell, values[0]) != values[0]
        if op == "between":
            return _cell_key(cell, values[0]) >= values[0] and _cell_key(cell, values[1]) <= values[1]
        key = _cell_key(cell, values[0])
        return {"<": key < values[0], "<=": key <= values[0], ">": key > values[0], ">=": key >= values[0]}[op]
    return test


_OP_WORDS = {"=": "is", "!=": "is not", "<": "is below", "<=": "is at most", ">": "is above", ">=": "is at least"}


def _describe(column: str, op: str, values: tuple) -> str:
    shown = [_label(v) for v in values]
    if op == "in":
        return f"{column} is one of [{', '.join(shown)}]"
    if op == "between":
        return f"{column} is between {shown[0]} and {shown[1]}"
    return f"{column} {_OP_WORDS[op]} {shown[0]}"


def _resolve_filter(f: Filter, ctx: _Ctx, stem: str, limits: TableLimits, errors: list[str]) -> _RFilter | None:
    column = ctx.column(stem, f.column)
    if column is None:
        errors.append(f"unknown column '{f.column}' in {stem}" + _close(_norm(f.column), list(ctx.columns(stem)),
                                                                         limits.max_suggestions, "columns", limits))
        return None
    if f.op not in OPS:
        errors.append(f"the operator '{f.op}' is not allowed; use {', '.join(OPS)}")
        return None
    kind = ctx.kind(stem, column)
    if kind == "empty":
        errors.append(f"the column {column} has no values")
        return None
    if kind == "text" and f.op not in ("=", "!=", "in"):
        errors.append(f"the text column {column} supports only =, != and in")
        return None
    values = f.value if isinstance(f.value, tuple) else (f.value,)
    if (f.op in ("in", "between")) != isinstance(f.value, tuple):
        errors.append(f"the operator {f.op} needs " + ("a list" if f.op in ("in", "between") else "a single value"))
        return None
    if f.op == "in" and not 1 <= len(values) <= limits.max_list:
        errors.append(f"'in' needs 1 to {limits.max_list} values")
        return None
    if f.op == "between" and len(values) != 2:
        errors.append("'between' needs exactly two values")
        return None
    try:
        typed = tuple(_convert(kind, v, ctx, stem, column) for v in values)
    except ValueError as e:
        errors.append(str(e))
        return None
    if f.op == "between" and _order(typed[0]) > _order(typed[1]):
        errors.append("'between' needs the lower value first")
        return None
    return _RFilter(column, f.op, typed, _make_test(kind, f.op, typed), _describe(column, f.op, typed))


def _check_decimals(decimals: int | None, limits: TableLimits, errors: list[str]) -> None:
    if decimals is not None and not 0 <= decimals <= limits.max_decimals:
        errors.append(f"decimals must be from 0 to {limits.max_decimals}")


def _resolve_expression(request: Request, earlier_ids: Collection[str], limits: TableLimits,
                        expr_limits: ExprLimits, errors: list[str]) -> _Plan | None:
    _check_decimals(request.decimals, limits, errors)
    try:
        names = names_in(request.expr, expr_limits)
    except ExprError as e:
        errors.append(f"the expression is not valid: {e}")
        return None
    unknown = [n for n in names if n not in earlier_ids]
    if unknown:
        errors.append(f"the expression uses {', '.join(unknown)}, which is not an earlier request with one number")
    return None if errors else _Plan(request, names=names)


def _resolve(request: Request, ctx: _Ctx, earlier_ids: Collection[str], limits: TableLimits,
             expr_limits: ExprLimits = ExprLimits()) -> tuple[_Plan | None, list[str]]:
    errors: list[str] = []
    if request.kind == "expression":
        plan = _resolve_expression(request, earlier_ids, limits, expr_limits, errors)
        return plan, errors
    if request.kind != "aggregate":
        return None, ["kind must be \"aggregate\" or \"expression\""]
    stem = ctx.stem(request.table)
    if stem is None:
        names = ctx.stems()
        return None, [f"unknown table '{request.table}'" + _close(_norm(request.table), names, limits.max_list,
                                                                  "tables", limits)]
    _check_decimals(request.decimals, limits, errors)
    filters = [r for f in request.filters if (r := _resolve_filter(f, ctx, stem, limits, errors)) is not None]
    group_by: list[str] = []
    if len(request.group_by) > limits.max_group_by:
        errors.append(f"group_by takes at most {limits.max_group_by} columns")
    for name in request.group_by[:limits.max_group_by]:
        column = ctx.column(stem, name)
        if column is None:
            errors.append(f"unknown column '{name}' in {stem}" + _close(_norm(name), list(ctx.columns(stem)),
                                                                         limits.max_suggestions, "columns", limits))
        elif column in group_by:
            errors.append(f"group_by names {column} twice")
        else:
            group_by.append(column)
    fn, column, kind = _resolve_measure(request, ctx, stem, errors)
    key = ctx.key(stem)
    if request.top is not None:
        if not request.group_by:
            errors.append("top needs group_by")
        if not 1 <= request.top.n <= limits.max_top:
            errors.append(f"top n must be from 1 to {limits.max_top}")
    if request.per == "date":
        if key is None:
            errors.append(f"per \"date\" needs a table with a date column; {stem} has none")
        if fn not in ("sum", "mean", "min", "max"):
            errors.append("per \"date\" works with sum, mean, min or max")
        if column is not None and kind not in _NUMERIC:
            errors.append(f"per \"date\" needs a numeric column; {column} is {kind}")
        if request.group_by or request.top is not None:
            errors.append("per \"date\" cannot be combined with group_by or top")
    if request.missing_as_zero:
        _check_missing_as_zero(request, fn, key, group_by, filters, stem, errors)
    if errors:
        return None, errors
    return _Plan(request, stem, tuple(filters), tuple(group_by), fn, column, kind), []


def _resolve_measure(request: Request, ctx: _Ctx, stem: str, errors: list[str]) -> tuple[str, str | None, str]:
    measure = request.measure
    if measure is None:
        errors.append("an aggregate needs a measure")
        return "", None, ""
    if measure.fn not in FUNCTIONS:
        errors.append(f"the function '{measure.fn}' is not allowed; use {', '.join(FUNCTIONS)}")
        return "", None, ""
    column = None
    kind = ""
    if measure.column is not None:
        column = ctx.column(stem, measure.column)
        if column is None:
            errors.append(f"unknown column '{measure.column}' in {stem}"
                          + _close(_norm(measure.column), list(ctx.columns(stem)),
                                ctx.limits.max_suggestions, "columns", ctx.limits))
            return measure.fn, None, ""
        kind = ctx.kind(stem, column)
    elif measure.fn != "count":
        errors.append(f"{measure.fn} needs a column")
        return measure.fn, None, ""
    if measure.fn in ("sum", "mean") and kind not in _NUMERIC:
        errors.append(f"{measure.fn} needs a numeric column; {column} is {kind}")
    if measure.fn in ("min", "max") and kind not in _ORDERED:
        errors.append(f"{measure.fn} needs a number, date or time column; {column} is {kind}")
    return measure.fn, column, kind


def _check_missing_as_zero(request: Request, fn: str, key: DateKey | None, group_by: list[str],
                           filters: Sequence["_RFilter"], stem: str, errors: list[str]) -> None:
    if fn != "mean":
        errors.append("missing_as_zero works only with mean")
        return
    if key is None:
        errors.append(f"missing_as_zero needs a table with a date column; {stem} has none")
        return
    # A filter on another column would turn the rows it leaves out into "missing" cells.
    if any(f.column not in (key.date_column, key.subkey_column) for f in filters):
        errors.append("with missing_as_zero, filters are allowed only on the date column or the sub-key column")
        return
    if request.per == "date":
        return
    if key.subkey_column is None:
        errors.append(f"missing_as_zero needs a date column with a sub-key, or per \"date\"; {stem} has no sub-key")
        return
    if request.top is not None:
        errors.append("missing_as_zero cannot be combined with top")
    if len(group_by) > 1 or (group_by and group_by[0] not in (key.date_column, key.subkey_column)):
        errors.append("with missing_as_zero, group_by can only be the date column or the sub-key column")


def validate(request: Request, tables: Tables, earlier_ids: Collection[str],
             limits: TableLimits = TableLimits(), expr_limits: ExprLimits = ExprLimits()) -> list[str]:
    """The reasons a request is not valid (empty: valid). `earlier_ids` are the ids of earlier requests that gave
    exactly one number: the only names an expression may use."""
    return _resolve(request, _Ctx(tables, limits), earlier_ids, limits, expr_limits)[1]


# ---------------------------------------------------------------------------------------------------------- running

def _dec_value(total: Decimal) -> int | float | None:
    if total == total.to_integral_value() and abs(total) < Decimal(10) ** 18:
        return int(total)
    value = float(total)
    return value if math.isfinite(value) else None


def _raws(rows: Sequence[Row], column: str) -> list[str]:
    return [v for v in (row.get(column, "").strip() for row in rows) if v]


def _extreme(raws: list[str], kind: str, fn: str) -> int | float | str:
    typed = [cell_value(r, kind) for r in raws]
    best = (min if fn == "min" else max)(typed, key=lambda v: _norm_dt(v) if isinstance(v, datetime) else v)
    return best if isinstance(best, (int, float)) else best.isoformat()


def _aggregate(fn: str, column: str | None, kind: str, rows: Sequence[Row]) -> int | float | str | None:
    if fn == "count":
        return len(rows) if column is None else len(_raws(rows, column))
    raws = _raws(rows, column or "")
    if fn == "count_distinct":
        return len({cell_value(r, kind) if kind != "datetime" else _norm_dt(cell_value(r, kind)) for r in raws})
    if not raws:
        return None
    if fn in ("min", "max"):
        return _extreme(raws, kind, fn)
    total = sum((Decimal(r) for r in raws), Decimal(0))
    return _dec_value(total if fn == "sum" else total / len(raws))


def _shown(value: int | float, decimals: int) -> str:
    if isinstance(value, int):
        return str(value)
    return f"{round_half_up(value, decimals):.{decimals}f}"


def _fact(name: str, value: int | float | str | None, decimals: int, table: str, empty: str = "",
          extra: str = "", unit: str = "") -> Fact:
    """`extra` says in words which denominator or scope a number has, after `shown <rounded>`."""
    if isinstance(value, (int, float)):
        note = f"shown {_shown(value, decimals)}" + (f"; {extra}" if extra else "")
    else:
        note = empty if value is None else ""
    return Fact("analysis", name, value, unit, (RowRef(table),) if table else (), note)


def _gkey(value: object) -> tuple:
    if value is None:
        return (0, 0)
    return (1, _norm_dt(value) if isinstance(value, datetime) else value)


def _sub_key(label: str) -> tuple:
    number = parse_number(label)
    return (0, number, "") if number is not None else (1, 0, label)


def _fn_text(plan: _Plan) -> str:
    column = plan.column
    return {"count": "count of rows" if column is None else f"count of filled cells of {column}",
            "count_distinct": f"number of distinct values of {column}", "sum": f"sum of {column}",
            "mean": f"mean of {column}", "min": f"smallest value of {column}",
            "max": f"largest value of {column}"}[plan.fn]


def _unit(plan: _Plan) -> str:
    if plan.fn == "count":
        return "rows" if plan.column is None else "values"
    return "values" if plan.fn == "count_distinct" else ""


def _where(plan: _Plan) -> str:
    return " where " + " and ".join(f.desc for f in plan.filters) if plan.filters else ""


def _scope(plan: _Plan, rows: Sequence[Row]) -> list[Row]:
    return [r for r in rows if all(f.test(r.get(f.column, "")) for f in plan.filters)]


def _base(rid: str, plan: _Plan) -> str:
    return f"[{rid}] {_fn_text(plan)} in table {plan.table}{_where(plan)}"


def _decimals(plan: _Plan, limits: TableLimits) -> int:
    return limits.default_decimals if plan.request.decimals is None else plan.request.decimals


def _empty_note(k: int) -> str:
    return "no rows match" if k == 0 else "no values in the column"


def _run_plain(rid: str, plan: _Plan, rows: list[Row], limits: TableLimits) -> list[Fact]:
    value = _aggregate(plan.fn, plan.column, plan.column_kind, rows)
    name = f"{_base(rid, plan)} ({len(rows)} rows)"
    return [_fact(name, value, _decimals(plan, limits), plan.table, _empty_note(len(rows)), unit=_unit(plan))]


def _groups(plan: _Plan, rows: list[Row], columns: tuple[str, ...], ctx: _Ctx,
            keyer: Callable[[Row, str], object] | None = None) -> dict[tuple, list[Row]]:
    groups: dict[tuple, list[Row]] = {}
    for row in rows:
        gk = tuple((keyer(row, c) if keyer else cell_value(row.get(c, ""), ctx.kind(plan.table, c)))
                   for c in columns)
        groups.setdefault(gk, []).append(row)
    return groups


def _group_text(columns: Sequence[str], values: tuple) -> str:
    return ", ".join(f"{c}={_label(v)}" for c, v in zip(columns, values))


def _left_out(rid: str, plan: _Plan, count: int, shown: int) -> Fact:
    note = (f"{_fn_text(plan)} in table {plan.table}{_where(plan)} grouped by {', '.join(plan.group_by)}; "
            f"only the first {shown} groups are shown")
    return Fact("analysis", f"[{rid}] groups not shown", count, "groups", (RowRef(plan.table),), note)


def _run_grouped(rid: str, plan: _Plan, rows: list[Row], ctx: _Ctx, limits: TableLimits,
                 rl: RequestLimits) -> list[Fact]:
    groups = _groups(plan, rows, plan.group_by, ctx)
    if not groups:
        name = f"{_base(rid, plan)} grouped by {', '.join(plan.group_by)} (0 rows)"
        return [_fact(name, None, 0, plan.table, "no rows match")]
    entries = [(gk, _aggregate(plan.fn, plan.column, plan.column_kind, grows), len(grows))
               for gk, grows in sorted(groups.items(), key=lambda item: tuple(_gkey(v) for v in item[0]))]
    top = plan.request.top
    tied: list[tuple] = []
    if top is not None:
        have = sorted((e for e in entries if e[1] is not None), key=lambda e: e[1], reverse=top.order == "desc")
        ordered = have + [e for e in entries if e[1] is None]
        entries = ordered[:top.n]
        if len(ordered) > top.n and entries[-1][1] is not None:
            tied = [e for e in ordered[top.n:] if e[1] == entries[-1][1]]
    cap = max(1, min(limits.max_groups, rl.max_group_facts))
    shown, rest = entries[:cap], entries[cap:]
    facts = [_fact(f"{_base(rid, plan)} for {_group_text(plan.group_by, gk)} ({k} rows)", value,
                   _decimals(plan, limits), plan.table, "no values in the column", unit=_unit(plan))
             for gk, value, k in shown]
    if rest:
        facts.append(_left_out(rid, plan, len(rest), len(shown)))
    if tied:
        labels = [_group_text(plan.group_by, e[0]) for e in tied]
        shown_labels = "; ".join(labels[:limits.max_shown])
        if len(labels) > limits.max_shown:
            shown_labels += f"; and {len(labels) - limits.max_shown} more"
        name = (f"[{rid}] groups tied with the last group of the top {top.n if top else 0} of {_fn_text(plan)} "
                f"in table {plan.table}{_where(plan)}")
        facts.append(Fact("analysis", name, len(tied), "groups", (RowRef(plan.table),),
                          f"tied with {len(tied)} more groups: {shown_labels}"))
    return facts


def _per_date_totals(plan: _Plan, rows: list[Row], key: DateKey) -> dict[date, Decimal]:
    totals: dict[date, Decimal] = {}
    for row in rows:
        day = row_date(row, key)
        raw = row.get(plan.column or "", "").strip()
        if day is not None and raw:
            totals[day] = totals.get(day, Decimal(0)) + Decimal(raw)
    return totals


def _combine(fn: str, totals: Sequence[Decimal], divisor: int | None = None) -> int | float | None:
    if not totals or divisor == 0:
        return None
    if fn == "min":
        return _dec_value(min(totals))
    if fn == "max":
        return _dec_value(max(totals))
    total = sum(totals, Decimal(0))
    return _dec_value(total if fn == "sum" else total / (divisor or len(totals)))


def _run_per_date(rid: str, plan: _Plan, rows: list[Row], ctx: _Ctx, limits: TableLimits) -> list[Fact]:
    key = ctx.key(plan.table)
    assert key is not None
    totals = _per_date_totals(plan, rows, key)
    decimals = _decimals(plan, limits)
    head = f"[{rid}] {plan.fn} of the per-date totals of {plan.column} in table {plan.table}{_where(plan)}"
    if not totals:
        return [_fact(f"{head} (0 dates)", None, decimals, plan.table, "no rows match")]
    if not plan.request.missing_as_zero:
        return [_fact(f"{head} ({len(totals)} dates)", _combine(plan.fn, list(totals.values())), decimals,
                      plan.table)]
    scope_days = _dates_in_scope(plan, ctx, key)
    calendar = (max(scope_days) - min(scope_days)).days + 1
    values = list(totals.values())
    absent = max(0, calendar - len(totals))
    return [
        _fact(f"{head} over the dates present ({len(totals)} dates)", _combine("mean", values), decimals,
              plan.table, extra=f"mean over the {len(totals)} dates present"),
        _fact(f"{head} over calendar days from {min(scope_days).isoformat()} to {max(scope_days).isoformat()} "
              f"({calendar} days)", _combine("mean", values, calendar), decimals, plan.table,
              extra=f"mean counting the {absent} missing days as zero, over {calendar} days")]


def _dates_in_scope(plan: _Plan, ctx: _Ctx, key: DateKey) -> set[date]:
    tests = [f for f in plan.filters if f.column == key.date_column]
    days = {row_date(r, key) for r in ctx.tables.rows(plan.table) if all(f.test(r.get(f.column, "")) for f in tests)}
    days.discard(None)
    return days  # type: ignore[return-value]


def _labels_in_scope(plan: _Plan, ctx: _Ctx, key: DateKey) -> set[str]:
    tests = [f for f in plan.filters if f.column == key.subkey_column]
    labels = {row_subkey(r, key) for r in ctx.tables.rows(plan.table)
              if all(f.test(r.get(f.column, "")) for f in tests)}
    labels.discard(None)
    return labels  # type: ignore[return-value]


def _present_and_zero(rid: str, plan: _Plan, rows: list[Row], divisor: int, suffix: str,
                      decimals: int) -> list[Fact]:
    raws = _raws(rows, plan.column or "")
    total = sum((Decimal(r) for r in raws), Decimal(0))
    head = f"[{rid}] mean of {plan.column} in table {plan.table}{_where(plan)}{suffix}"
    present = _dec_value(total / len(raws)) if raws else None
    zero = _dec_value(total / divisor) if divisor else None
    absent = max(0, divisor - len(raws))
    return [
        _fact(f"{head} over the rows present ({len(raws)} rows)", present, decimals, plan.table, "no values",
              f"mean over the {len(raws)} rows present"),
        _fact(f"{head} counting missing cells as zero ({divisor} cells)", zero, decimals, plan.table,
              "no expected cells", f"mean counting the {absent} missing cells as zero, over {divisor} cells")]


def _run_missing(rid: str, plan: _Plan, rows: list[Row], ctx: _Ctx, limits: TableLimits,
                 rl: RequestLimits) -> list[Fact]:
    key = ctx.key(plan.table)
    assert key is not None
    decimals = _decimals(plan, limits)
    dates, labels = _dates_in_scope(plan, ctx, key), _labels_in_scope(plan, ctx, key)
    if not plan.group_by:
        return _present_and_zero(rid, plan, rows, len(dates) * len(labels), "", decimals)
    by_date = plan.group_by[0] == key.date_column
    groups = _groups(plan, rows, plan.group_by, ctx,
                     (lambda r, c: row_date(r, key)) if by_date else (lambda r, c: row_subkey(r, key)))
    ordered = sorted(groups.items(), key=lambda item: _gkey(item[0][0]) if by_date else _sub_key(item[0][0] or ""))
    divisor = len(labels) if by_date else len(dates)
    cap = max(1, min(limits.max_groups, rl.max_group_facts // 2))  # two facts per group
    facts: list[Fact] = []
    for gk, grows in ordered[:cap]:
        suffix = f" for {_group_text(plan.group_by, gk)}"
        facts += _present_and_zero(rid, plan, grows, divisor, suffix, decimals)
    if len(ordered) > cap:
        facts.append(_left_out(rid, plan, len(ordered) - cap, cap))
    return facts


def _run_aggregate(rid: str, plan: _Plan, ctx: _Ctx, limits: TableLimits,
                   rl: RequestLimits = RequestLimits()) -> tuple[list[Fact], bool]:
    rows = _scope(plan, ctx.tables.rows(plan.table))
    request = plan.request
    if request.per == "date":
        facts = _run_per_date(rid, plan, rows, ctx, limits)
    elif request.missing_as_zero:
        facts = _run_missing(rid, plan, rows, ctx, limits, rl)
    elif plan.group_by:
        facts = _run_grouped(rid, plan, rows, ctx, limits, rl)
    else:
        facts = _run_plain(rid, plan, rows, limits)
    scalar = len(facts) == 1 and not plan.group_by and isinstance(facts[0].value, (int, float))
    return facts, scalar


def _number_out(value: float) -> int | float:
    return int(value) if value == int(value) and abs(value) < 1e15 else value


def _run_expression(rid: str, plan: _Plan, scalars: Mapping[str, int | float], limits: TableLimits,
                    expr_limits: ExprLimits = ExprLimits()) -> Fact:
    request = plan.request
    result = _number_out(evaluate(request.expr, scalars, expr_limits))
    used = [f"{n} = {fmt_number(scalars[n])}" for n in plan.names]
    joined = used[0] if len(used) == 1 else ", ".join(used[:-1]) + f" and {used[-1]}" if used else ""
    name = f"[{rid}] {request.expr.strip()}" + (f" with {joined}" if joined else "")
    decimals = limits.default_decimals if request.decimals is None else request.decimals
    return _fact(name, result, decimals, "")


def _wants_row_count(plan: _Plan) -> bool:
    request = plan.request
    return (plan.fn in ("sum", "mean") and not plan.group_by and request.per == "row"
            and not request.missing_as_zero)


def _scope_key(plan: _Plan) -> tuple:
    return plan.table, tuple(sorted(f.desc for f in plan.filters))


def _row_count_fact(rid: str, plan: _Plan, ctx: _Ctx) -> Fact:
    """How many rows a sum or a mean was over, as a fact of its own."""
    rows = _scope(plan, ctx.tables.rows(plan.table))
    return Fact("analysis", f"[{rid}] rows of table {plan.table}{_where(plan)}", len(rows), "rows",
                (RowRef(plan.table),), "")


def execute(requests: Sequence[Request], tables: Tables, limits: TableLimits = TableLimits(),
            expr_limits: ExprLimits = ExprLimits(),
            request_limits: RequestLimits = RequestLimits()) -> tuple[list[Fact], list[str]]:
    """Runs the valid requests in order, read-only. Returns the facts (topic "analysis") and the rejections, each
    `"<id>: <reason>"`. A request that is not valid or cannot be computed is rejected; the others still run."""
    ctx = _Ctx(tables, limits)
    facts: list[Fact] = []
    rejected: list[str] = []
    scalars: dict[str, int | float] = {}
    seen: set[str] = set()
    # The facts of each request, the row-count fact a sum or mean without grouping may get, and the plain counts.
    chunks: list[tuple[list[Fact], tuple[str, _Plan] | None]] = []
    counted: set[tuple] = set()
    for number, request in enumerate(requests):
        if number >= limits.max_requests:
            rejected.append(f"{request.id}: more than {limits.max_requests} requests, left out")
            continue
        if request.id in seen:
            rejected.append(f"{request.id}: the id is used twice")
            continue
        seen.add(request.id)
        plan, errors = _resolve(request, ctx, tuple(scalars), limits, expr_limits)
        if plan is None:
            rejected += [f"{request.id}: {e}" for e in errors]
            continue
        if request.kind == "expression":
            try:
                fact = _run_expression(request.id, plan, scalars, limits, expr_limits)
            except ExprError as e:
                rejected.append(f"{request.id}: {e}")
                continue
            chunks.append(([fact], None))
            scalars[request.id] = fact.value  # type: ignore[assignment]
            continue
        try:
            new, scalar = _run_aggregate(request.id, plan, ctx, limits, request_limits)
        except Exception:  # odd data must not lose the other requests
            rejected.append(f"{request.id}: could not be computed")
            continue
        chunks.append((new, (request.id, plan) if _wants_row_count(plan) else None))
        if plan.fn == "count" and plan.column is None and not plan.group_by and request.per == "row":
            counted.add(_scope_key(plan))
        if scalar:
            scalars[request.id] = new[0].value  # type: ignore[assignment]
    for new, extra in chunks:
        facts += new
        if extra is not None and _scope_key(extra[1]) not in counted:
            facts.append(_row_count_fact(extra[0], extra[1], ctx))
    return facts, rejected


# ------------------------------------------------------------------------------------------------------- the prompt

# One generic example: r1 and r2 give one number each, r3 is an expression over them, r4 shows group_by and top.
_EXAMPLE = (
    '{"requests": [{"id": "r1", "kind": "aggregate", "table": "<table>", "filters": [{"column": "<column>", '
    '"op": ">=", "value": 1}], "measure": {"fn": "sum", "column": "<column>"}, "decimals": 2}, '
    '{"id": "r2", "kind": "aggregate", "table": "<table>", "measure": {"fn": "count"}}, '
    '{"id": "r3", "kind": "expression", "expr": "round(r1 / r2, 1)", "decimals": 1}, '
    '{"id": "r4", "kind": "aggregate", "table": "<table>", "group_by": ["<column>"], '
    '"measure": {"fn": "mean", "column": "<column>"}, "top": {"n": 3, "order": "desc"}}]}')


_RANGED = ("int", "float", "date", "datetime", "time")

# What to count, what to sum and which values to filter with: the small model confuses them without it.
_RULES = (
    "Rules: How many / number of / most / fewest <things> counts ROWS: {\"fn\": \"count\"} with no column, filters "
    "for the condition, group_by the column that names the groups; count_distinct when distinct values of a column "
    "are asked. Use sum only for a total of a quantity, in the column that holds that quantity; mean for an average. "
    "Filter a text column only with a value listed for it: a condition given in words is a filter = on the column "
    "whose listed values contain it.")


def _column_text(ctx: _Ctx, stem: str, column: str) -> str:
    """The column with its kind; a text column with few values lists them with counts, a number or a date has its
    range."""
    kind = ctx.kind(stem, column)
    raws = _raws(ctx.tables.rows(stem), column)
    if kind == "text":
        counts = Counter(raws)
        if len(counts) > ctx.limits.max_listed_values:
            return f"{column} (text; {len(counts)} distinct values)"
        cut = ctx.limits.max_listed_chars
        listed = ", ".join(f"{value[:cut]} {n}" for value, n in counts.most_common())
        return f"{column} (text; {len(counts)} value{'s' if len(counts) != 1 else ''}: {listed})"
    if kind in _RANGED and raws:
        return f"{column} {kind} {_shown_extreme(raws, kind, 'min')}..{_shown_extreme(raws, kind, 'max')}"
    return f"{column} {kind}"


def _shown_extreme(raws: list[str], kind: str, fn: str) -> str:
    value = _extreme(raws, kind, fn)
    return fmt_number(value) if isinstance(value, (int, float)) else str(value)


def request_prompt(tables: Tables, limits: TableLimits = TableLimits(), part: str | None = None) -> str:
    """The compact text of call A: the tables, the grammar with one generic example and the rules. With `part`, the
    requests are for that part of the question only (the caller asks once per part)."""
    ctx = _Ctx(tables, limits)
    lines = []
    if part is not None:
        lines.append("These requests are for this part of the question only: "
                     f"{' '.join(part.split())}. Ask only for the numbers this part needs.")
    lines.append("Tables:")
    for stem in ctx.stems()[:limits.max_list]:
        columns = list(ctx.columns(stem).values())
        parts = ", ".join(_column_text(ctx, stem, c) for c in columns[:limits.max_prompt_columns])
        key = ctx.key(stem)
        if key is None:
            key_text = ""
        else:
            key_text = f"; date key {key.date_column}" + (f" + sub-key {key.subkey_column}" if key.subkey_column
                                                           and not key.from_datetime else "")
            key_text += " (time of day is the sub-key)" if key.from_datetime and key.subkey_column else ""
        lines.append(f"- {stem} ({len(tables.rows(stem))} rows): {parts}{key_text}")
    lines += [
        f"Ask for the numbers you need. Reply with JSON only, at most {limits.max_requests} requests; "
        '{"requests": []} when none is needed. Use only the table and column names above.',
        _EXAMPLE,
        _RULES,
        "op: = != < <= > >= in between (in takes a list, between [low, high]). Dates as YYYY-MM-DD. "
        "fn: count (column optional), count_distinct, sum, mean, min, max (sum and mean need a numeric column).",
        f"Optional: filters, group_by (at most {limits.max_group_by} columns), top (needs group_by, n up to {limits.max_top}), "
        'per "date" (the fn over the per-date totals), missing_as_zero (only mean, on a table with a date key and '
        "sub-key: also gives the mean with every missing date/sub-key cell counted as 0), decimals. "
        "An expression uses ids of earlier requests with one number, + - * /, parentheses, round(x, n), abs, "
        "min, max, and constants from the documents. Each request may carry \"part\": a few words on what it answers.",
    ]
    return "\n".join(lines)
