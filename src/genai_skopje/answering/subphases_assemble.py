"""Deterministic P6 assembly into `Understanding` and linkage with `correct_understanding` (D1-P, 27.11.2026).

Combines surface literal facts (P1, P2) with narrow model subphase readings (P3, P4, P5), validates the assembled
JSON through the unchanged `parse_understanding`, and optionally runs the unchanged `correct_understanding`.
"""

import json

from genai_skopje.answering.correction import correct_understanding
from genai_skopje.answering.lexicon import Lexicon
from genai_skopje.answering.output import OutputError
from genai_skopje.answering.subphases_extract import P1Facts, P2Facts
from genai_skopje.answering.subphases_parse import P3Reading, P4Reading, P5Period, P5Reading
from genai_skopje.answering.understanding import Understanding, parse_understanding


DECIMALS_UNMATCHED = "decimals_unmatched"


def decimals_marks(p1: P1Facts, p3: P3Reading) -> tuple[str, ...]:
    """Mark `decimals_unmatched` when P3 sets an integer `decimals` outside the literal decimals of `p1`."""
    if p3.decimals is None:
        return ()
    allowed = {*p1.question_decimals, *p1.context_decimals}
    return () if p3.decimals in allowed else (DECIMALS_UNMATCHED,)


def _periods_by_part(p5: P5Reading | None, part_count: int) -> dict[int, list[P5Period]]:
    grouped: dict[int, list[P5Period]] = {idx: [] for idx in range(1, part_count + 1)}
    if p5 is None or not p5.has_period:
        return grouped
    for item in p5.periods:
        if not 1 <= item.part_index <= part_count:
            raise OutputError("bad_part_index")
        grouped[item.part_index].append(item)
    return grouped


def assemble_p6(
    p1: P1Facts,
    p2: P2Facts,
    p3: P3Reading,
    p4: P4Reading,
    p5: P5Reading | None,
    lexicon: Lexicon,
) -> Understanding:
    """Assemble P1-P5 into a single `Understanding` validated through `parse_understanding`."""
    _ = p2
    part_count = len(p3.parts)
    if len(p4.part_ops) != part_count:
        raise OutputError("wrong_part_count")
    by_idx = {item.part_index: item for item in p4.part_ops}
    temporal = _periods_by_part(p5, part_count)
    parts_json: list[dict[str, object]] = []
    for idx, p3_part in enumerate(p3.parts, start=1):
        op_item = by_idx[idx]
        filters: list[dict[str, object]] = [
            {
                "column": flt.column,
                "value": flt.value,
                "polarity": flt.polarity,
                "comparator": flt.comparator,
            }
            for flt in op_item.filters
        ]
        filters.extend(
            {
                "column": per.column,
                "period": {"start": per.start, "end": per.end},
                "polarity": per.polarity,
                "comparator": per.comparator,
            }
            for per in temporal[idx]
        )
        compare = (
            {"lhs": op_item.compare.lhs, "op": op_item.compare.op, "rhs": op_item.compare.rhs}
            if op_item.compare is not None else None
        )
        parts_json.append({
            "op": op_item.op,
            "measure": p3_part.measure,
            "entity": p3_part.entity,
            "source": p3_part.source,
            "table": p3_part.table,
            "filters": filters,
            "part": op_item.part,
            "whole": op_item.whole,
            "old": op_item.old,
            "new": op_item.new,
            "compare": compare,
            "depends_on": list(op_item.depends_on),
        })
    payload = {
        "parts": parts_json,
        "answer_type": p3.answer_type,
        "decimals": p3.decimals,
    }
    return parse_understanding(json.dumps(payload, ensure_ascii=False), lexicon)


def assemble_and_correct(
    p1: P1Facts,
    p2: P2Facts,
    p3: P3Reading,
    p4: P4Reading,
    p5: P5Reading | None,
    question: str,
    lexicon: Lexicon,
) -> tuple[Understanding, Understanding, tuple[str, ...]]:
    """Assemble raw `Understanding` via P6 and run `correct_understanding`, returning `(raw, corrected, marks)`."""
    raw = assemble_p6(p1, p2, p3, p4, p5, lexicon)
    corrected, marks = correct_understanding(raw, question, lexicon)
    return raw, corrected, tuple(dict.fromkeys((*decimals_marks(p1, p3), *marks)))
