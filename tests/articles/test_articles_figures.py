"""Numbers, thresholds and arithmetic of article figures (invented sentences)."""

from __future__ import annotations

import pytest

from genai_skopje.articles.figures import (
    Number,
    Threshold,
    complement,
    consistent_counts,
    fmt,
    implied_count,
    meets,
    numbers_in,
    rank,
    share,
    thresholds_in,
)

EXAMPLE_UNITS = ("minutes", "m", "cm", "km", "hours", "million", "percent", "per cent", "metres")
EXAMPLE_WORDS = {
    "min": ("at least", "minimum", "min."),
    "max": ("at most", "maximum"),
    "lt": ("less than", "below", "under"),
    "gt": ("more than", "above", "over"),
}


def num(text: str, units=EXAMPLE_UNITS, percent_words=()) -> Number:
    found = numbers_in(text, units, percent_words)
    assert len(found) == 1, found
    return found[0]


def pct(value: float, decimals: int) -> Number:
    return Number(value, f"{value}%", decimals, True, None, 0, 0, None, None)


# ---------------------------------------------------------------- numbers_in


def test_plain_integer_and_decimal():
    n = num("a walk of 41.25 later")
    assert (n.value, n.text, n.decimals, n.percent, n.unit) == (41.25, "41.25", 2, False, None)
    assert (n.start, n.end, n.low, n.high) == (10, 15, None, None)
    k = num("seven of 12 left")
    assert (k.value, k.decimals) == (12.0, 0)


def test_thousands_separator_and_negative():
    n = num("a total of 1,204 trips")
    assert (n.value, n.text, n.decimals) == (1204.0, "1,204", 0)
    big = num("1,204,500.5 units")
    assert (big.value, big.decimals) == (1204500.5, 1)
    assert num("a change of -3.5 here").value == -3.5
    assert num("a change of −3.5 here").value == -3.5
    assert num("fell to -7").value == -7.0


def test_minus_after_a_word_is_not_a_sign():
    assert [n.value for n in numbers_in("plan-5 only", ())] == [5.0]


def test_percent_symbol_with_and_without_space():
    n = num("a share of 12.5% overall")
    assert (n.value, n.text, n.percent, n.decimals, n.unit) == (12.5, "12.5%", True, 1, None)
    assert num("a share of 12.5 % overall").text == "12.5 %"


def test_percent_words_only_when_passed():
    plain = num("about 12.5 percent of trips")
    assert (plain.percent, plain.unit, plain.text) == (False, "percent", "12.5 percent")
    word = num("about 12.5 percent of trips", percent_words=("percent",))
    assert (word.percent, word.unit) == (True, None)
    spaced = num("about 12.5 per cent of trips", percent_words=("Per Cent",))
    assert (spaced.percent, spaced.unit, spaced.text) == (True, None, "12.5 per cent")
    assert num("about 12.5 percent of trips", units=()).unit is None


def test_unit_with_and_without_space_and_longest_match():
    assert num("a rail of 2.75 m long").unit == "m"
    assert num("a rail of 2.75m long").unit == "m"
    assert num("a trip of 43 minutes").unit == "minutes"
    assert num("a trip of 43 Minutes").unit == "minutes"
    assert num("a gap of 5 metres").unit == "metres"
    # "m" must not be taken from the start of another word
    assert num("a gap of 5 mice").unit is None
    assert num("a gap of 5 xm").unit is None


def test_unit_million():
    n = num("a city of 3.4 million people")
    assert (n.value, n.text, n.unit) == (3.4, "3.4 million", "million")


def test_empty_units_given():
    n = num("a rail of 2.75 m long", units=())
    assert (n.unit, n.text) == (None, "2.75")


def test_range_with_dash_to_and_unit():
    n = num("a width of 1.15–1.45 m here")
    assert (n.value, n.low, n.high, n.unit, n.decimals) == (1.15, 1.15, 1.45, "m", 2)
    assert n.text == "1.15–1.45 m"
    n2 = num("between 10-20 hours")
    assert (n2.value, n2.low, n2.high, n2.unit) == (10.0, 10.0, 20.0, "hours")
    n3 = num("between 10 to 20.5 hours")
    assert (n3.low, n3.high, n3.decimals) == (10.0, 20.5, 1)
    n4 = num("from -3 to -1 degrees")
    assert (n4.low, n4.high) == (-3.0, -1.0)
    n5 = num("from 10% to 20% of trips")
    assert (n5.low, n5.high, n5.percent) == (10.0, 20.0, True)
    n6 = num("a rate of 10–20% of trips")
    assert (n6.low, n6.high, n6.percent) == (10.0, 20.0, True)


def test_interval_in_brackets_and_parentheses():
    n = num("The median walk was 41.25 minutes [36.10–47.80] in the hill district")
    assert (n.value, n.text, n.unit, n.low, n.high) == (41.25, "41.25 minutes", "minutes", 36.10, 47.80)
    assert n.end == n.start + len("41.25 minutes")
    p = num("a rate of 12.5% (10.2-14.9) overall")
    assert (p.value, p.percent, p.low, p.high) == (12.5, True, 10.2, 14.9)
    glued = num("a rate of 12.5[10.2–14.9] overall")
    assert (glued.value, glued.low, glued.high) == (12.5, 10.2, 14.9)
    inner_pct = num("a rate of 12.5% (10.2% to 14.9%) overall")
    assert (inner_pct.low, inner_pct.high) == (10.2, 14.9)
    semi = num("a rate of 12.5 (10.2; 14.9) overall")
    assert (semi.low, semi.high) == (10.2, 14.9)
    assert [x.value for x in numbers_in("a rate of 12.5 [10.2–14.9] and 3", ())] == [12.5, 3.0]


def test_references_are_not_numbers():
    assert numbers_in("The slope is steep [12].", ()) == []
    assert numbers_in("The slope is steep [3,4] and [5, 6, 7].", ()) == []
    assert numbers_in("The slope is steep [3–5].", ()) == []
    assert numbers_in("The slope is steep [3-5].", ()) == []
    assert [n.value for n in numbers_in("Steep [3,4] at 7.5 per cent", ())] == [7.5]
    assert numbers_in("[12]", ()) == []
    assert numbers_in("[3-5]", ("m",)) == []


def test_integer_bracket_range_after_number_or_unit_is_an_interval():
    n = num("a count of 12 [10–14] stops")
    assert (n.value, n.low, n.high) == (12.0, 10.0, 14.0)
    pc = num("a rate of 12% [10-14]")
    assert (pc.low, pc.high) == (10.0, 14.0)
    u = num("a width of 3 m [2-4]")
    assert (u.unit, u.low, u.high) == ("m", 2.0, 4.0)
    # a unit word only counts when it stands alone before the bracket
    assert numbers_in("an item [3-5]", ("m",)) == []


def test_p_values_and_years_are_kept():
    p = num("the result held (p < 0.05) overall")
    assert (p.value, p.unit, p.decimals) == (0.05, None, 2)
    y = num("in 2044 the survey began")
    assert (y.value, y.unit, y.text) == (2044.0, None, "2044")


def test_several_numbers_in_order_and_glued_tokens_skipped():
    values = [n.value for n in numbers_in("3 of 10 stops, then 2.5 km; route H5N1b 4", ("km",))]
    assert values == [3.0, 10.0, 2.5, 4.0]
    assert numbers_in("no digits here", ("m",)) == []
    assert [n.value for n in numbers_in("x1,5", ())] == []


# -------------------------------------------------------------- thresholds_in


def test_threshold_each_op_with_words_between():
    t = thresholds_in("Cleats are spaced at least 2.40 metres apart", EXAMPLE_WORDS, EXAMPLE_UNITS)
    assert t == [Threshold("min", 2.40, "metres", "at least 2.40 metres", 18)]
    mx = thresholds_in("Slopes stay at most 8 % in this district", EXAMPLE_WORDS, EXAMPLE_UNITS)
    assert [(x.op, x.value, x.unit) for x in mx] == [("max", 8.0, None)]
    lt = thresholds_in("Waits are less than 5 minutes", EXAMPLE_WORDS, EXAMPLE_UNITS)
    assert [(x.op, x.value, x.unit, x.text) for x in lt] == [("lt", 5.0, "minutes", "less than 5 minutes")]
    gt = thresholds_in("Crowds above 40 people", EXAMPLE_WORDS, EXAMPLE_UNITS)
    assert [(x.op, x.value) for x in gt] == [("gt", 40.0)]
    dotted = thresholds_in("min. berth depth 1.8 m", EXAMPLE_WORDS, EXAMPLE_UNITS)
    assert [(x.op, x.value, x.unit, x.text, x.start) for x in dotted] == [
        ("min", 1.8, "m", "min. berth depth 1.8 m", 0)
    ]


def test_threshold_gap_limit_and_punctuation():
    words = {"min": ("at least",)}
    ok = thresholds_in("at least one two three 5", words, ())
    assert [x.value for x in ok] == [5.0]
    assert thresholds_in("at least one two three four 5", words, ()) == []
    assert thresholds_in("at least one two three four 5", words, (), max_between=4)[0].value == 5.0
    assert thresholds_in("at least. 5", words, ()) == []
    assert thresholds_in("at least", words, ()) == []
    assert thresholds_in("at least 5", {"min": ("",)}, ()) == []


def test_threshold_phrase_needs_whole_words_and_longest_wins():
    words = {"gt": ("over",), "min": ("no less than", "less"), "lt": ("less than",)}
    assert thresholds_in("moreover 5", {"gt": ("over",)}, ()) == []
    t = thresholds_in("it is no less than 5", words, ())
    assert [(x.op, x.value, x.start) for x in t] == [("min", 5.0, 6)]
    two = thresholds_in("at least 4 and below 9", EXAMPLE_WORDS, ())
    assert [(x.op, x.value) for x in two] == [("min", 4.0), ("lt", 9.0)]
    case = thresholds_in("AT LEAST 4", EXAMPLE_WORDS, ())
    assert [(x.op, x.text) for x in case] == [("min", "AT LEAST 4")]


@pytest.mark.parametrize(
    ("op", "value", "expected"),
    [
        ("min", 2.4, True), ("min", 2.39, False), ("min", 2.41, True),
        ("max", 2.4, True), ("max", 2.41, False), ("max", 2.39, True),
        ("lt", 2.4, False), ("lt", 2.39, True), ("lt", 2.41, False),
        ("gt", 2.4, False), ("gt", 2.41, True), ("gt", 2.39, False),
    ],
)
def test_meets_at_the_boundary(op, value, expected):
    assert meets(value, Threshold(op, 2.4, None, "", 0)) is expected


def test_meets_unknown_op():
    with pytest.raises(ValueError):
        meets(1.0, Threshold("eq", 1.0, None, "", 0))


# ----------------------------------------------------------------- arithmetic


def test_fmt_rounds_half_up_on_decimal_value():
    assert fmt(0.125, 2) == "0.13"
    assert fmt(0.124, 2) == "0.12"
    assert fmt(2.675, 2) == "2.68"
    assert fmt(-0.125, 2) == "-0.13"
    assert fmt(1.005, 2) == "1.01"
    assert fmt(2.5, 0) == "3"
    assert fmt(7, 1) == "7.0"
    assert fmt(-0.001, 2) == "0.00"
    assert fmt(-0.0, 1) == "0.0"


def test_share_rounding_and_ties():
    assert share(1, 3) == "33.33"
    assert share(2, 3) == "66.67"
    assert share(1, 8) == "12.50"
    assert share(1, 800) == "0.13"  # 0.125 ties up
    assert share(1, 1600) == "0.06"  # 0.0625 rounds down
    assert share(0, 5) == "0.00"
    assert share(-1, 3) == "-33.33"
    with pytest.raises(ValueError):
        share(1, 0)


def test_complement_single_and_range():
    n = num("a rate of 12.5% [10.2–14.9] overall")
    c = complement(n)
    assert (c.value, c.text, c.decimals, c.percent) == (87.5, "87.5%", 1, True)
    assert (c.low, c.high) == (85.1, 89.8)
    plain = complement(num("a rate of 7% overall"))
    assert (plain.value, plain.text, plain.low, plain.high) == (93.0, "93%", None, None)
    tiny = complement(num("a rate of 0.3% overall"))
    assert tiny.value == 99.7
    assert (tiny.start, tiny.end) == (10, 14)


def test_complement_needs_percent():
    with pytest.raises(ValueError):
        complement(num("a width of 5 m"))


def test_implied_count_exact_and_nearest():
    assert implied_count(pct(12.5, 1), 40) == 5
    assert implied_count(pct(66.7, 1), 15) == 10
    assert implied_count(pct(12.0, 0), 25) == 3
    # no integer prints 12.5%: nearest to the exact 2.5 (half up)
    assert implied_count(pct(12.5, 1), 20) == 3
    assert implied_count(pct(12.0, 0), 10) == 1  # 10% is the nearest to 1.2
    assert implied_count(pct(0.0, 1), 7) == 0
    assert implied_count(pct(100.0, 0), 7) == 7
    assert implied_count(pct(160.0, 0), 7) == 7  # clamped to the whole
    assert implied_count(pct(0.0, 0), 7.9) == 0


def test_implied_count_bad_whole():
    with pytest.raises(ValueError):
        implied_count(pct(10.0, 0), 0)


def test_consistent_counts_one_solution():
    # 66.7% of 15 -> 10; 40.0% of 25 -> 10; only n=10 works for both wholes
    got = consistent_counts([pct(66.7, 1), pct(40.0, 1)], [15, 25], 40)
    assert got == [(10, (15, 25))]


def test_consistent_counts_several_solutions_and_distinct_wholes():
    got = consistent_counts([pct(50.0, 0)], [10, 20], 35)
    assert got == [(5, (10,)), (10, (20,))]
    # the same whole cannot serve two percents
    assert consistent_counts([pct(50.0, 0), pct(50.0, 0)], [10], 35) == []
    both = consistent_counts([pct(50.0, 0), pct(25.0, 0)], [10, 20], 35)
    assert both == [(5, (10, 20))]


def test_consistent_counts_rounding_edge_and_none():
    # 1 of 8 is 12.5%: matches at one decimal, not 12.6
    assert consistent_counts([pct(12.5, 1)], [8], 8) == [(1, (8,))]
    assert consistent_counts([pct(12.6, 1)], [8], 8) == []
    # a whole of zero never matches
    assert consistent_counts([pct(0.0, 0)], [0], 5) == []
    # 13% of 8 does not exist at whole numbers
    assert consistent_counts([pct(13.0, 0)], [8], 8) == [(1, (8,))]  # 12.5 ties up to 13
    assert consistent_counts([pct(31.0, 0)], [8], 8) == []


def test_consistent_counts_degenerate_inputs():
    assert consistent_counts([], [10], 5) == []
    assert consistent_counts([pct(50.0, 0), pct(50.0, 0)], [10], 5) == []


def test_rank_descending_ascending_and_ties():
    items = [("north", 3.0), ("east", 5.5), ("west", 3.0), ("south", 1.0)]
    assert rank(items, True) == [("east", 5.5), ("north", 3.0), ("west", 3.0), ("south", 1.0)]
    assert rank(items, False) == [("south", 1.0), ("north", 3.0), ("west", 3.0), ("east", 5.5)]
    assert rank([], True) == []
