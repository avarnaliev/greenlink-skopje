"""Cold-start speed of the date tools on 180,000 rows: each call under one second (every value distinct, so no
cache helps; the parse of each call starts from the raw text)."""

import sys
import time
from datetime import date, time as clock

import pytest

from genai_skopje.linked.dates import (DateConvention, Window, count_on_date, weekday_mismatch_facts,
                                       window_count_facts)

ROWS = 180_000
LIMIT = 1.0
RUNS = 3
UNDER_COVERAGE = sys.gettrace() is not None  # the tracer slows every line: only the values are asserted then
WEEKDAY_CODES = {str(n + 1): name for n, name in enumerate(
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])}


def big_columns() -> dict[str, list[str]]:
    # every stamp differs: day 1-28 of one month, hour, minute and second spread over the rows
    when = [f"2031-03-{i % 28 + 1:02d} {i % 24:02d}:{i // 24 % 60:02d}:{i // 1440 % 60:02d}" for i in range(ROWS)]
    return {"when": when, "dow": [str(i % 7 + 1) for i in range(ROWS)]}


def timed(build, call) -> tuple[float, list]:
    """The best time of RUNS runs of `call(columns)`, each on columns freshly built (outside the timing), and the result."""
    best = float("inf")
    for _ in range(RUNS):
        columns = build()
        start = time.perf_counter()
        result = call(columns)
        best = min(best, time.perf_counter() - start)
    return best, result


def fast(elapsed: float) -> bool:
    return UNDER_COVERAGE or elapsed < LIMIT


def test_the_stamps_are_distinct():
    assert len(set(big_columns()["when"])) > 150_000


def test_count_on_date_cold_under_a_second():
    elapsed, [fact] = timed(lambda: big_columns(), lambda columns: count_on_date(columns, "t", "when", date(2031, 3, 3)))
    assert fact.value == sum(1 for i in range(ROWS) if i % 28 + 1 == 3)
    assert fast(elapsed), elapsed


def test_window_count_cold_under_a_second():
    windows = [Window(clock(9), clock(17))]
    elapsed, [fact] = timed(lambda: big_columns(), lambda columns: window_count_facts(columns, "t", "when", windows, frozenset({0, 1, 2, 3, 4})))
    # 1 March 2031 is a Saturday: day d is a weekday unless (d - 1) % 7 is 0 or 1
    assert fact.value == sum(1 for i in range(ROWS) if 9 <= i % 24 < 17 and (i % 28) % 7 not in (0, 1))
    assert fast(elapsed), elapsed


def test_weekday_mismatch_cold_under_a_second():
    elapsed, [fact] = timed(lambda: big_columns(), lambda columns: weekday_mismatch_facts(columns, "t", "when", "dow", WEEKDAY_CODES))
    assert fact.value == sum(1 for i in range(ROWS) if (i % 28 + 1 + 4) % 7 != i % 7)  # 1 March is weekday 5 (Sat)
    assert fast(elapsed), elapsed


FORMATS = {
    "dmy-dot": ("{d:02d}.03.2031 {t}", DateConvention.DMY),
    "dmy-slash": ("{d:02d}/03/2031 {t}", DateConvention.DMY),
    "mdy-slash": ("03/{d:02d}/2031 {t}", DateConvention.MDY),
}


def non_iso_columns(layout: str) -> dict[str, list[str]]:
    # same distinct stamps as `big_columns`, written day-first or month-first
    pattern = FORMATS[layout][0]
    when = [pattern.format(d=i % 28 + 1, t=f"{i % 24:02d}:{i // 24 % 60:02d}:{i // 1440 % 60:02d}")
            for i in range(ROWS)]
    return {"when": when, "dow": [str(i % 7 + 1) for i in range(ROWS)]}


@pytest.mark.parametrize("layout", FORMATS)
def test_non_iso_count_on_date_cold_under_a_second(layout):
    elapsed, [fact] = timed(lambda: non_iso_columns(layout), lambda columns: count_on_date(columns, "t", "when", date(2031, 3, 3), FORMATS[layout][1]))
    assert fact.value == sum(1 for i in range(ROWS) if i % 28 + 1 == 3)
    assert fast(elapsed), elapsed
    print(f"count_on_date {layout}: {elapsed:.3f} s")


@pytest.mark.parametrize("layout", FORMATS)
def test_non_iso_window_count_cold_under_a_second(layout):
    windows = [Window(clock(9), clock(17))]
    elapsed, [fact] = timed(lambda: non_iso_columns(layout), lambda columns: window_count_facts(columns, "t", "when", windows, frozenset({0, 1, 2, 3, 4}),
                                                       FORMATS[layout][1]))
    assert fact.value == sum(1 for i in range(ROWS) if 9 <= i % 24 < 17 and (i % 28) % 7 not in (0, 1))
    assert fast(elapsed), elapsed
    print(f"window_count_facts {layout}: {elapsed:.3f} s")


@pytest.mark.parametrize("layout", FORMATS)
def test_non_iso_weekday_mismatch_cold_under_a_second(layout):
    elapsed, [fact] = timed(lambda: non_iso_columns(layout), lambda columns: weekday_mismatch_facts(columns, "t", "when", "dow", WEEKDAY_CODES,
                                                           FORMATS[layout][1]))
    assert fact.value == sum(1 for i in range(ROWS) if (i % 28 + 1 + 4) % 7 != i % 7)
    assert fast(elapsed), elapsed
    print(f"weekday_mismatch_facts {layout}: {elapsed:.3f} s")
