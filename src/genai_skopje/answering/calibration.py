"""The calibration of the prompt estimate (package D2, 16.11.2026).

Before a call, the prompt's tokens are estimated (packing.estimate_tokens times [model] estimate_scale); the server
counts them after it (prompt_eval_count), and the run log has both in each call_finish line. Only the first call of
each question is taken: the server may leave out of its count the part of a later prompt it has kept from an earlier
call. The report gives the ratio of the count to the estimate at p50 and p95 (nearest rank) and suggests
estimate_scale times p95, rounded up to SCALE_DECIMALS decimals. Nothing changes by itself: the scale is set by hand
under [model].
"""

import json
import math
from dataclasses import dataclass

PERCENTILES = (50, 95)
SCALE_DECIMALS = 2
# A float product such as 1.1 * 100 = 110.00000000000001 is rounded first, so the ceiling never adds a step by itself.
_PLACES = 9


@dataclass(frozen=True)
class Calibration:
    count: int
    p50: float
    p95: float
    suggested_scale: float


def _count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def first_calls(log_text: str) -> list[float]:
    """The ratio of the server's count to the estimate of each question's first call, where both are known; a line
    that is not JSON is passed over."""
    first: dict[object, dict] = {}
    for line in log_text.splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(entry, dict) and entry.get("type") == "call_finish":
            first.setdefault(entry.get("id"), entry)
    return [entry["prompt_eval_count"] / entry["estimate"] for entry in first.values()
            if _count(entry.get("prompt_eval_count")) and _count(entry.get("estimate")) and entry["estimate"] > 0]


def percentile(sorted_values: list[float], percent: int) -> float:
    """The nearest-rank percentile of values sorted from the smallest."""
    return sorted_values[math.ceil(percent / 100 * len(sorted_values)) - 1]


def calibrate(log_text: str, scale: float) -> Calibration | None:
    """The calibration of the run log `log_text` for the present estimate_scale; None without a first call."""
    ratios = sorted(first_calls(log_text))
    if not ratios:
        return None
    p50, p95 = (percentile(ratios, percent) for percent in PERCENTILES)
    step = 10 ** SCALE_DECIMALS
    return Calibration(len(ratios), p50, p95, math.ceil(round(scale * p95 * step, _PLACES)) / step)
