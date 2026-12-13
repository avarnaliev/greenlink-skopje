"""Speed of the computations on a 180,000-row linked table. Building the tables and their indexes is timed apart (it
may take longer); each computation afterwards must run under one second."""

import sys
import time

import pytest

from genai_skopje.linked.compute import Count, Filter, count_facts, share_facts, sum_facts, threshold_facts
from genai_skopje.linked.lookup import lookup_facts
from genai_skopje.linked.relations import relation_facts
from tablefixtures import big_set

LIMIT_S = 1.0
RUNS = 3
UNDER_COVERAGE = sys.gettrace() is not None  # the tracer slows every line: only the values are asserted then
YOUNG = Filter("member", "age", "<", (5,))
BOTH = ("ev_key", "sub_no")


@pytest.fixture(scope="module")
def big():
    started = time.perf_counter()
    ts = big_set(180_000)
    built = time.perf_counter()
    for name, way in (("event", ("ev_key",)), ("unit", BOTH), ("unit", ("ev_key",)), ("member", BOTH),
                      ("member", ("ev_key",))):
        ts.tables[name].index(way)
    indexed = time.perf_counter()
    print(f"\nbuild tables {built - started:.2f} s, indexes {indexed - built:.2f} s")
    return ts


def timed(function, *args, fresh=None):
    """The facts and the best time of RUNS runs; `fresh` builds new () arguments for every run, outside the timing."""
    best = float("inf")
    for _ in range(RUNS):
        call_args = fresh() if fresh else args
        started = time.perf_counter()
        facts = function(*call_args)
        best = min(best, time.perf_counter() - started)
    return facts, best


def fast(seconds):
    return UNDER_COVERAGE or seconds < LIMIT_S


def test_table_sizes(big):
    assert big.tables["member"].n_rows == 180_000
    assert big.tables["unit"].n_rows == 90_000 and big.tables["event"].n_rows == 30_000


def test_count_with_a_linked_filter(big):
    # unit u holds members 2u and 2u+1 with ages (2u % 90) and (2u % 90) + 1; a member is young when 2u % 90 is
    # 0, 2 or 4: 3 of the 45 even residues, so 90,000 / 45 * 3 = 6,000 units (10,000 members have age < 5)
    facts, seconds = timed(count_facts, big, Count("unit", filters=(YOUNG,), way=BOTH))
    print(f"count with linked filter {seconds:.3f} s, value {facts[0].value}")
    assert fast(seconds)
    assert facts[0].value == 6_000


def test_distinct_count(big):
    facts, seconds = timed(count_facts, big, Count("member", unit=("ev_key", "sub_no"), filters=(YOUNG,)))
    print(f"distinct count {seconds:.3f} s, value {facts[0].value}")
    assert fast(seconds) and facts[0].value == 6_000


def test_share(big):
    count = Count("unit", filters=(YOUNG,), way=BOTH)
    facts, seconds = timed(share_facts, big, count, "flag_a")
    print(f"share {seconds:.3f} s, value {facts[0].value}")
    assert fast(seconds) and facts[0].value == 6_000 / 90_000


def test_sum(big):
    # prob = (ev_key % 100) / 100. Event e holds members 6(e-1)..6(e-1)+5, of ages i % 90: only the events with
    # (e - 1) % 15 == 0 hold an age below 5. Those are e = 15m + 1, m = 0..1999, whose e % 100 repeats every 20 steps
    # as 1, 16, ..., 96 (sum 970); 100 periods give 97,000 / 100 = 970.0
    facts, seconds = timed(sum_facts, big, Count("event", filters=(YOUNG,), way=("ev_key",)), "prob")
    print(f"sum {seconds:.3f} s, value {facts[0].value}")
    assert fast(seconds) and facts[0].unit == "sum" and facts[0].value == pytest.approx(970.0)


def test_threshold(big):
    facts, seconds = timed(threshold_facts, big, Count("member"), "age", 5)
    print(f"threshold {seconds:.3f} s, value {facts[0].value}")
    assert fast(seconds) and facts[0].value == 10_000


# Cold start: tables just built, no index yet; the first call builds what it needs and must still be fast.
def test_cold_relation_facts():
    facts, seconds = timed(relation_facts, fresh=lambda: (big_set(180_000),))
    print(f"cold relation_facts {seconds:.3f} s, {len(facts)} facts")
    assert fast(seconds)
    assert {(f.name, f.value) for f in facts} >= {
        ("distinct keys shared by table 'event' and table 'unit' when linked by ev_key", 30_000),
        ("distinct keys shared by table 'member' and table 'unit' when linked by ev_key + sub_no", 90_000)}
    assert not any("flag_a" in f.name or "by sub_no" in f.name for f in facts)


def test_cold_lookup_facts():
    facts, seconds = timed(lookup_facts, fresh=lambda: (big_set(180_000), "unit", {"ev_key": "7", "sub_no": "2"}))
    print(f"cold lookup_facts {seconds:.3f} s, {len(facts)} facts")
    assert fast(seconds)
    by = {f.name: f.value for f in facts}
    assert by["number of rows of table 'member' linked to row 20 of table 'unit' by ev_key + sub_no"] == 2
    assert by["number of rows of table 'member' linked to row 20 of table 'unit' by ev_key"] == 6


def test_cold_count_with_a_linked_filter():
    facts, seconds = timed(count_facts, fresh=lambda: (big_set(180_000), Count("unit", filters=(YOUNG,), way=BOTH)))
    print(f"cold count with linked filter {seconds:.3f} s, value {facts[0].value}")
    assert fast(seconds) and facts[0].value == 6_000
