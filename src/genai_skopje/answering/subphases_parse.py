"""Closed JSON schemas, strict parsers, and prompt part formatters for subphases P3, P4, and P5 (D1-P, 27.11.2026).

Each subphase uses a narrow JSON schema with closed enum values, bounded integer/array constraints, and
`additionalProperties: false`, rejecting malformed or inconsistent replies with a deterministic `OutputError` code.
"""

from dataclasses import dataclass

from genai_skopje.answering.lexicon import COMPARATORS, EQUALS, MAX_DECIMALS, Lexicon
from genai_skopje.answering.output import OutputError
from genai_skopje.answering.understanding import (
    ANSWER_TYPES,
    EXCLUDE,
    INCLUDE,
    Compare,
    _compare,
    _object,
    _text,
)

_OPERAND_KEYS = ("part", "whole", "old", "new")


@dataclass(frozen=True)
class P3Part:
    measure: str
    entity: str
    source: str = ""
    table: str = ""


@dataclass(frozen=True)
class P3Reading:
    parts: tuple[P3Part, ...]
    answer_type: str
    decimals: int | None = None


@dataclass(frozen=True)
class P4Filter:
    column: str
    value: str
    polarity: str = INCLUDE
    comparator: str = EQUALS


@dataclass(frozen=True)
class P4PartOp:
    part_index: int
    op: str
    depends_on: tuple[int, ...] = ()
    part: str = ""
    whole: str = ""
    old: str = ""
    new: str = ""
    compare: Compare | None = None
    filters: tuple[P4Filter, ...] = ()


@dataclass(frozen=True)
class P4Reading:
    part_ops: tuple[P4PartOp, ...]


@dataclass(frozen=True)
class P5Period:
    part_index: int
    column: str
    start: str
    end: str
    polarity: str = INCLUDE
    comparator: str = EQUALS


@dataclass(frozen=True)
class P5Reading:
    has_period: bool
    periods: tuple[P5Period, ...] = ()


def p3_schema(max_parts: int = 6, *, max_decimals: int = MAX_DECIMALS) -> dict:
    """Closed JSON schema for subphase P3 (ordered answer parts, answer_type, and bounded decimals)."""
    text = {"type": "string"}
    item = {
        "type": "object",
        "properties": {"measure": text, "entity": text, "source": text, "table": text},
        "required": ["measure", "entity"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "parts": {"type": "array", "minItems": 1, "maxItems": max_parts, "items": item},
            "answer_type": {"type": "string", "enum": list(ANSWER_TYPES)},
            "decimals": {
                "anyOf": [
                    {"type": "integer", "minimum": 0, "maximum": max_decimals},
                    {"type": "null"},
                ],
            },
        },
        "required": ["parts", "answer_type"],
        "additionalProperties": False,
    }


def p4_schema(lexicon: Lexicon, part_count: int) -> dict:
    """Closed JSON schema for subphase P4 with bounded `part_index` and `depends_on`."""
    top = max(1, part_count)
    value = {"type": ["string", "number"]}
    compare_obj = {
        "type": "object",
        "properties": {
            "lhs": value,
            "op": {"type": "string", "enum": list(COMPARATORS[:5])},
            "rhs": value,
        },
        "required": ["lhs", "op", "rhs"],
        "additionalProperties": False,
    }
    flt_item = {
        "type": "object",
        "properties": {
            "column": {"type": "string"},
            "value": value,
            "polarity": {"type": "string", "enum": [INCLUDE, EXCLUDE]},
            "comparator": {"type": "string", "enum": list(COMPARATORS)},
        },
        "required": ["column", "value", "polarity", "comparator"],
        "additionalProperties": False,
    }
    part_item = {
        "type": "object",
        "properties": {
            "part_index": {"type": "integer", "minimum": 1, "maximum": top},
            "op": {"type": "string", "enum": list(lexicon.ops)},
            "depends_on": {
                "type": "array",
                "maxItems": max(0, part_count - 1),
                "items": {"type": "integer", "minimum": 1, "maximum": top},
            },
            "part": value,
            "whole": value,
            "old": value,
            "new": value,
            "compare": {"anyOf": [{"type": "null"}, compare_obj]},
            "filters": {"type": "array", "items": flt_item},
        },
        "required": ["part_index", "op", "depends_on", "filters"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "part_ops": {
                "type": "array",
                "minItems": part_count,
                "maxItems": part_count,
                "items": part_item,
            }
        },
        "required": ["part_ops"],
        "additionalProperties": False,
    }


def p5_schema(part_count: int) -> dict:
    """Closed JSON schema for subphase P5 (verbatim temporal conditions per part with bounded `part_index`)."""
    top = max(1, part_count)
    period_item = {
        "type": "object",
        "properties": {
            "part_index": {"type": "integer", "minimum": 1, "maximum": top},
            "column": {"type": "string"},
            "start": {"type": "string"},
            "end": {"type": "string"},
            "polarity": {"type": "string", "enum": [INCLUDE, EXCLUDE]},
            "comparator": {"type": "string", "enum": list(COMPARATORS)},
        },
        "required": ["part_index", "column", "start", "end", "polarity", "comparator"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {
            "has_period": {"type": "boolean"},
            "periods": {"type": "array", "items": period_item},
        },
        "required": ["has_period", "periods"],
        "additionalProperties": False,
    }


def _required_non_empty(data: dict, key: str) -> str:
    val = _text(data, key, required=True)
    if not val:
        raise OutputError("missing_field")
    return val


def _checked_polarity(data: dict) -> str:
    if "polarity" not in data or data["polarity"] is None:
        raise OutputError("missing_field")
    pol = data["polarity"]
    if pol not in (INCLUDE, EXCLUDE):
        raise OutputError("bad_polarity")
    return pol


def _checked_comparator(data: dict) -> str:
    if "comparator" not in data or data["comparator"] is None:
        raise OutputError("missing_field")
    cmp_op = data["comparator"]
    if cmp_op not in COMPARATORS:
        raise OutputError("bad_comparator")
    return cmp_op


def parse_p3(raw: str, *, max_parts: int = 6, max_decimals: int = MAX_DECIMALS) -> P3Reading:
    """Parse and validate a P3 reply into `P3Reading` (`entity` may be empty text, matching `understanding.py`)."""
    data = _object(raw)
    if "parts" not in data or "answer_type" not in data:
        raise OutputError("missing_field")
    raw_parts = data["parts"]
    if not isinstance(raw_parts, list) or not raw_parts:
        raise OutputError("no_parts")
    if len(raw_parts) > max_parts:
        raise OutputError("too_many_parts")
    parsed: list[P3Part] = []
    for item in raw_parts:
        if not isinstance(item, dict):
            raise OutputError("bad_field")
        parsed.append(P3Part(
            measure=_required_non_empty(item, "measure"),
            entity=_text(item, "entity", required=True),
            source=_text(item, "source"),
            table=_text(item, "table"),
        ))
    answer_type = data["answer_type"]
    if answer_type not in ANSWER_TYPES:
        raise OutputError("bad_answer_type")
    decimals = data.get("decimals")
    if decimals is not None and (
        isinstance(decimals, bool) or not isinstance(decimals, int) or not 0 <= decimals <= max_decimals
    ):
        raise OutputError("bad_decimals")
    return P3Reading(tuple(parsed), answer_type, decimals)


def _parse_p4_filter(raw: object) -> P4Filter:
    if not isinstance(raw, dict):
        raise OutputError("bad_field")
    column = _required_non_empty(raw, "column")
    value = _text(raw, "value", required=True)
    return P4Filter(column, value, _checked_polarity(raw), _checked_comparator(raw))


def parse_p4(raw: str, lexicon: Lexicon, part_count: int) -> P4Reading:
    """Parse and validate a batched P4 reply for `1..part_count`, returning entries ordered by `part_index`."""
    data = _object(raw)
    if "part_ops" not in data:
        raise OutputError("missing_field")
    raw_ops = data["part_ops"]
    if not isinstance(raw_ops, list):
        raise OutputError("bad_field")
    if len(raw_ops) != part_count:
        raise OutputError("wrong_part_count")
    seen: set[int] = set()
    by_idx: dict[int, P4PartOp] = {}
    for item in raw_ops:
        if not isinstance(item, dict):
            raise OutputError("bad_field")
        if "part_index" not in item or "depends_on" not in item or "filters" not in item:
            raise OutputError("missing_field")
        idx = item["part_index"]
        if isinstance(idx, bool) or not isinstance(idx, int) or not 1 <= idx <= part_count or idx in seen:
            raise OutputError("bad_part_index")
        seen.add(idx)
        op = _text(item, "op", required=True)
        if op not in lexicon.ops:
            raise OutputError("bad_op")
        depends = item["depends_on"]
        if not isinstance(depends, list) or not all(
            isinstance(d, int) and not isinstance(d, bool) and 1 <= d <= part_count and d != idx for d in depends
        ):
            raise OutputError("bad_depends_on")
        flts = item["filters"]
        if not isinstance(flts, list):
            raise OutputError("bad_field")
        operands = {key: _text(item, key) for key in _OPERAND_KEYS}
        by_idx[idx] = P4PartOp(
            part_index=idx,
            op=op,
            depends_on=tuple(dict.fromkeys(depends)),
            filters=tuple(_parse_p4_filter(f) for f in flts),
            compare=_compare(item.get("compare")),
            **operands,
        )
    return P4Reading(tuple(by_idx[i] for i in range(1, part_count + 1)))


def parse_p5(raw: str, part_count: int) -> P5Reading:
    """Parse and validate a P5 temporal reply for `1..part_count`."""
    data = _object(raw)
    if "has_period" not in data or "periods" not in data:
        raise OutputError("missing_field")
    has_period = data["has_period"]
    raw_periods = data["periods"]
    if not isinstance(has_period, bool) or not isinstance(raw_periods, list):
        raise OutputError("bad_field")
    if not has_period:
        if raw_periods:
            raise OutputError("inconsistent_periods")
        return P5Reading(False, ())
    if not raw_periods:
        raise OutputError("inconsistent_periods")
    parsed: list[P5Period] = []
    for item in raw_periods:
        if not isinstance(item, dict):
            raise OutputError("bad_field")
        if "part_index" not in item:
            raise OutputError("missing_field")
        idx = item["part_index"]
        if isinstance(idx, bool) or not isinstance(idx, int) or not 1 <= idx <= part_count:
            raise OutputError("bad_part_index")
        col = _required_non_empty(item, "column")
        start = _text(item, "start", required=True)
        end = _text(item, "end", required=True)
        if not start and not end:
            raise OutputError("bad_period")
        parsed.append(P5Period(idx, col, start, end, _checked_polarity(item), _checked_comparator(item)))
    return P5Reading(True, tuple(parsed))


def format_p3_parts(p3: P3Reading) -> str:
    """Render numbered P3 parts `(1)..(K)` for P4's user prompt."""
    lines: list[str] = []
    for idx, part in enumerate(p3.parts, start=1):
        base = f'({idx}) measure="{part.measure}", entity="{part.entity}"'
        if part.source:
            base += f', source="{part.source}"'
        if part.table:
            base += f', table="{part.table}"'
        lines.append(base)
    return "\n".join(lines)


def format_p5_parts(p3: P3Reading, p4: P4Reading) -> str:
    """Render numbered parts with P4 `op`, `depends_on`, operands, and non-temporal filters for P5."""
    lines: list[str] = []
    for idx, (part, op_item) in enumerate(zip(p3.parts, p4.part_ops), start=1):
        entity_suffix = f" ({part.entity})" if part.entity else ""
        line = f"({idx}) {op_item.op}: {part.measure}{entity_suffix}"
        if op_item.depends_on:
            line += f"; depends_on={list(op_item.depends_on)}"
        operands = [
            f'{key}="{getattr(op_item, key)}"'
            for key in _OPERAND_KEYS if getattr(op_item, key)
        ]
        if op_item.compare is not None:
            operands.append(f"compare={op_item.compare.lhs} {op_item.compare.op} {op_item.compare.rhs}")
        if operands:
            line += "; " + ", ".join(operands)
        if op_item.filters:
            rendered_flts = [
                f'{"exclude " if flt.polarity == EXCLUDE else ""}{flt.column} {flt.comparator} "{flt.value}"'
                for flt in op_item.filters
            ]
            line += f"; filters=[{', '.join(rendered_flts)}]"
        lines.append(line)
    return "\n".join(lines)
