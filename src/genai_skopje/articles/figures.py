"""Numbers, thresholds and the arithmetic of article figures.

Everything here is pure computation: the program, not a model, finds the printed
numbers of a sentence, compares them with thresholds, and does the shares,
the complements and the rounding. Every word list (units, threshold phrases, percent
words) is a parameter; nothing in this module is specific to one document.

Rounding is half up on the exact decimal value (never binary floats), so a tie
such as 0.125 rounded to two decimals gives 0.13.
"""

from __future__ import annotations

import math
import re
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import ROUND_HALF_UP, Context, Decimal
from itertools import permutations

_MINUS = "−"
_DASHES = "–—−-"

_CORE = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_SIGNED = r"[-" + _MINUS + r"]?" + _CORE
_NUM_RE = re.compile(
    r"(?:(?<![\w.," + _MINUS + r"-])[-" + _MINUS + r"])?(?<![\w.,])" + _CORE
)
_PERCENT_RE = re.compile(r"[  ]?%")
_RANGE_RE = re.compile(
    r"(?:\s*[" + _DASHES + r"]\s*|\s+to\s+)(?P<n>" + _SIGNED + r")"
)
_CI_RE = re.compile(
    r"\s*[\[(]\s*(?P<a>" + _SIGNED + r")\s*(?:%\s*)?(?:[" + _DASHES + r"]|to|;)\s*"
    r"(?P<b>" + _SIGNED + r")\s*(?:%\s*)?[\])]"
)
# A limit phrase and its number are at most this many characters apart (the words between them are fewer anyway).
_MAX_BETWEEN_CHARS = 1000
_REFERENCE_RE = re.compile(r"\[\s*\d+(?:\s*[,–—-]\s*\d+)*\s*\]")
# Room for every finite float (309 digits) and the decimals asked, so that rounding never overflows its precision.
_CONTEXT = Context(prec=400)


@dataclass(frozen=True)
class Number:
    """A number as printed in a sentence."""

    value: float
    text: str
    decimals: int
    percent: bool
    unit: str | None
    start: int
    end: int
    low: float | None
    high: float | None


@dataclass(frozen=True)
class Threshold:
    """A limit stated in words: ``op`` is "min", "max", "lt" or "gt"."""

    op: str
    value: float
    unit: str | None
    text: str
    start: int


def _to_float(raw: str) -> float:
    return float(raw.replace(",", "").replace(_MINUS, "-"))


def _decimals(raw: str) -> int:
    return len(raw.split(".")[1]) if "." in raw else 0


def _dec(x: float | Decimal) -> Decimal:
    """The exact decimal value of a number as printed: a float goes through its shortest repr, a Decimal stays."""
    return x if isinstance(x, Decimal) else Decimal(repr(float(x)))


def _round_dec(x: Decimal, decimals: int) -> Decimal:
    return x.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP, context=_CONTEXT)


def _usable(raw: str, max_chars: int | None) -> bool:
    """Whether a printed number may be converted: no longer than `max_chars` and a finite float."""
    return (max_chars is None or len(raw) <= max_chars) and math.isfinite(_to_float(raw))


def _mask_references(text: str, units: Sequence[str]) -> str:
    """Blank out citation brackets such as ``[12]``, ``[3,4]``, ``[5-7]``.

    A bracket of integers joined by dashes only stays when it directly follows a
    number or a unit (``12 [10-14]`` is a range, not a citation).
    """

    # Only the tail before a bracket is looked at (the longest unit and one character before it), so that the time is
    # linear in the text.
    named = sorted((u for u in units if u), key=len, reverse=True)
    longest = len(named[0]) + 1 if named else 0
    unit_end = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(u) for u in named) + r")$", re.IGNORECASE) if named else None

    def attached(end: int) -> bool:
        if not end:
            return False
        if text[end - 1].isdigit() or text[end - 1] == "%":
            return True
        return unit_end is not None and unit_end.search(text[max(0, end - longest):end]) is not None

    def blank(m: re.Match[str]) -> str:
        body = m.group()
        if "," not in body and re.search(r"[–—-]", body):
            end = m.start()
            while end and text[end - 1].isspace():
                end -= 1
            if attached(end):
                return body
        return " " * len(body)

    return _REFERENCE_RE.sub(blank, text)


def numbers_in(
    text: str, units: tuple[str, ...], percent_words: tuple[str, ...] = (), max_chars: int | None = None
) -> list[Number]:
    """All numbers printed in ``text``, in reading order.

    Handles thousands separators, decimals, signs, ``%``, ranges (``a-b``,
    ``a to b``; the value is the low end), a range printed right after a number
    (``12.5 [10.2-14.9]``, ``12.5% (10.2-14.9)``) and a unit from ``units`` right
    after it. A unit listed in ``percent_words`` makes the number a percent.
    Bracketed citations are not numbers; nor is a number longer than ``max_chars`` characters (a range end or an
    interval end that long is not read either) or one that is no finite float.
    """
    masked = _mask_references(text, units)
    by_fold = {u.casefold(): u for u in units if u}
    unit_re = None
    if by_fold:
        alts = "|".join(re.escape(u) for u in sorted(by_fold, key=len, reverse=True))
        unit_re = re.compile(r"[  ]?(" + alts + r")(?!\w)", re.IGNORECASE)
    percent_fold = {w.casefold() for w in percent_words}

    out: list[Number] = []
    pos = 0
    while True:
        m = _NUM_RE.search(masked, pos)
        if m is None:
            break
        raw = m.group()
        low = _to_float(raw) if max_chars is None or len(raw) <= max_chars else math.inf
        if not math.isfinite(low):
            pos = m.end()
            continue
        decimals = _decimals(raw)
        high: float | None = None
        end = m.end()
        percent = False
        p = _PERCENT_RE.match(masked, end)
        if p:
            percent, end = True, p.end()
        r = _RANGE_RE.match(masked, end)
        if r and not _usable(r.group("n"), max_chars):
            r = None
        if r:
            high = _to_float(r.group("n"))
            decimals = max(decimals, _decimals(r.group("n")))
            end = r.end()
            p = _PERCENT_RE.match(masked, end)
            if p:
                percent, end = True, p.end()
        unit = None
        if unit_re is not None:
            u = unit_re.match(masked, end)
            if u:
                unit = by_fold[u.group(1).casefold()]
                end = u.end()
                if unit.casefold() in percent_fold:
                    percent, unit = True, None
        low_ci: float | None = low if high is not None else None
        high_ci = high
        scan = end
        if high is None:
            ci = _CI_RE.match(masked, end)
            if ci and not (_usable(ci.group("a"), max_chars) and _usable(ci.group("b"), max_chars)):
                ci = None
            if ci:
                low_ci, high_ci = _to_float(ci.group("a")), _to_float(ci.group("b"))
                scan = ci.end()
                # A unit printed after the range: "12.5 [10.2-14.9] minutes".
                after = unit_re.match(masked, scan) if unit is None and unit_re is not None else None
                if after:
                    unit = by_fold[after.group(1).casefold()]
                    scan = end = after.end()
                    if unit.casefold() in percent_fold:
                        percent, unit = True, None
        out.append(
            Number(
                value=low,
                text=text[m.start():end],
                decimals=decimals,
                percent=percent,
                unit=unit,
                start=m.start(),
                end=end,
                low=low_ci,
                high=high_ci,
            )
        )
        pos = scan
    return out


def thresholds_in(
    text: str,
    words: Mapping[str, tuple[str, ...]],
    units: tuple[str, ...],
    max_between: int = 3,
    max_chars: int | None = None,
) -> list[Threshold]:
    """Limits stated as a phrase followed (within ``max_between`` words) by a number.

    ``words`` maps an op ("min", "max", "lt", "gt") to its phrases. When several
    phrases lead to the same number the longest phrase wins. Numbers longer than ``max_chars`` are not read.
    """
    found = numbers_in(text, units, (), max_chars)
    best: dict[int, tuple[int, int, str]] = {}  # number index -> (length, start, op)
    starts = [num.start for num in found]
    for op, phrases in words.items():
        for phrase in phrases:
            if not phrase:
                continue
            tail = r"(?!\w)" if phrase[-1].isalnum() or phrase[-1] == "_" else ""
            rx = re.compile(r"(?<!\w)" + re.escape(phrase) + tail, re.IGNORECASE)
            for pm in rx.finditer(text):
                i = bisect_left(starts, pm.end())       # the first number after the phrase
                if i == len(found) or found[i].start - pm.end() > _MAX_BETWEEN_CHARS:
                    continue
                between = text[pm.end():found[i].start]
                if re.search(r"[.;:!?]", between) or len(between.split()) > max_between:
                    continue
                if i not in best or len(phrase) > best[i][0]:
                    best[i] = (len(phrase), pm.start(), op)
    result = [
        Threshold(
            op=op,
            value=found[i].value,
            unit=found[i].unit,
            text=text[start:found[i].end],
            start=start,
        )
        for i, (_, start, op) in best.items()
    ]
    return sorted(result, key=lambda t: t.start)


def meets(value: float, threshold: Threshold) -> bool:
    """Whether ``value`` satisfies the threshold (min >=, max <=, lt <, gt >)."""
    if threshold.op == "min":
        return value >= threshold.value
    if threshold.op == "max":
        return value <= threshold.value
    if threshold.op == "lt":
        return value < threshold.value
    if threshold.op == "gt":
        return value > threshold.value
    raise ValueError(f"unknown threshold op: {threshold.op!r}")


def fmt(x: float | Decimal, decimals: int) -> str:
    """Fixed decimals, rounded half up on the exact decimal value, never ``-0.00``."""
    q = _round_dec(_dec(x), decimals)
    if q == 0:
        q = abs(q)
    return f"{q:.{decimals}f}"


def share(part: float, whole: float) -> str:
    """``part / whole * 100`` with 2 decimals, as text."""
    if whole == 0:
        raise ValueError("the whole is zero")
    return fmt(_dec(part) / _dec(whole) * 100, 2)


def complement(n: Number) -> Number:
    """``100 - value`` of a percent; a range swaps its ends; decimals are kept."""
    if not n.percent:
        raise ValueError("complement needs a percent")

    def comp(x: float) -> Decimal:
        return Decimal(100) - _dec(x)

    value = comp(n.value)
    return replace(
        n,
        value=float(value),
        text=fmt(value, n.decimals) + "%",
        low=None if n.high is None else float(comp(n.high)),
        high=None if n.low is None else float(comp(n.low)),
    )


def _matches(count: int, whole: float, percent: Number) -> bool:
    if whole == 0:
        return False
    got = _round_dec(Decimal(count) / _dec(whole) * 100, percent.decimals)
    return got == _round_dec(_dec(percent.value), percent.decimals)


def implied_count(printed_percent: Number, whole: float) -> int:
    """The integer nearest to ``percent * whole / 100`` (half up), kept between 0 and ``whole``.

    It is the count the printed percent points at. It is not checked that this count
    prints as ``printed_percent`` (see ``consistent_counts`` for that check).
    """
    if whole <= 0:
        raise ValueError("the whole must be positive")
    exact = _dec(printed_percent.value) * _dec(whole) / 100
    count = int(exact.quantize(Decimal(1), rounding=ROUND_HALF_UP, context=_CONTEXT))
    return max(0, min(count, int(whole)))


def consistent_counts(
    percents: Sequence[Number], wholes: Sequence[float], max_count: int
) -> list[tuple[int, tuple[float, ...]]]:
    """Counts ``n`` that give every printed percent over a distinct whole.

    Returns ``(n, wholes)`` where ``wholes[i]`` is the whole assigned to
    ``percents[i]``, sorted by ``n`` (then by the assignment); ``[]`` when none.
    """
    if not percents or len(percents) > len(wholes):
        return []
    found: set[tuple[int, tuple[float, ...]]] = set()
    for n in range(max_count + 1):
        for picks in permutations(range(len(wholes)), len(percents)):
            if all(_matches(n, wholes[j], p) for p, j in zip(percents, picks)):
                found.add((n, tuple(wholes[j] for j in picks)))
    return sorted(found)


def rank(items: Sequence[tuple[str, float]], descending: bool) -> list[tuple[str, float]]:
    """Items ordered by value; equal values keep their input order."""
    return sorted(items, key=lambda item: item[1], reverse=descending)
