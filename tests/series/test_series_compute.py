import pytest

from genai_skopje.series.compute import (changes, changes_summary, convert, coverage, extremes, gap, label_range, mean,
                                         pooled_share, product, ratio, row_summary, screen, values_at)
from genai_skopje.series.table import Column, Row, Table

OUT = Column(1, "B", "Widget output (MWh) shipped", False, "MWh")
WASTE = Column(2, "C", "Widget output (kWh) wasted", False, "kWh")
SHARE = Column(3, "D", "Share lost (%)", True, None)
CRATES = Column(4, "E", "Crate count", False, None)

ROWS = (
    Row("2031/2032", 2, (None, 120.5, 20000.0, 0.25, 4.0)),
    Row("2032/2033", 3, (None, 130.25, 30000.0, 0.5, None)),
    Row("2033/2034", 4, (None, 130.25, None, 0.25, 8.0)),
    Row("2034/2035", 5, (None, 100.0, 10000.0, 0.75, 8.0)),
)
T = Table("src1", ("gadget", "report"), "Sheet1", (OUT, WASTE, SHARE, CRATES), ROWS, "A1:E9", 7)

SHORT = Table("src2", ("other",), "S", (OUT,), (
    Row("31/32", 2, (None, 60.0)), Row("32/33", 3, (None, 0.0)), Row("33/34", 4, (None, None))), None, 4)


def one(facts):
    assert len(facts) == 1
    return facts[0]


# ---------------------------------------------------------------- convert

@pytest.mark.parametrize("value,unit_in,unit_out,expected", [
    (2500.0, "kWh", "MWh", 2.5), (2.5, "MWh", "kWh", 2500.0), (3.0, "GWh", "MWh", 3000.0),
    (1.0, "TWh", "GWh", 1000.0), (4.0, "kWh", "kWh", 4.0), (1500.0, "W", "kW", 1.5),
    (2.0, "MW", "kW", 2000.0), (5000.0, "kVA", "MVA", 5.0), (2.0, "MVA", "kVA", 2000.0),
    (3.0, "kg", "g", 3000.0), (250.0, "mm", "m", 0.25), (4.0, "m", "mm", 4000.0), (2.0, "km", "m", 2000.0),
    (7.0, "crates", "crates", 7.0)])
def test_convert(value, unit_in, unit_out, expected):
    assert convert(value, unit_in, unit_out) == pytest.approx(expected)


def test_convert_rejects_different_quantities():
    with pytest.raises(ValueError):
        convert(1.0, "kWh", "kW")


def test_convert_rejects_unknown_unit():
    with pytest.raises(ValueError):
        convert(1.0, "crates", "kWh")
    with pytest.raises(ValueError):
        convert(1.0, "%", "kWh")


def test_convert_never_treats_apparent_power_as_power():
    with pytest.raises(ValueError):
        convert(1.0, "kVA", "kW")


# ---------------------------------------------------------------- values_at

def test_values_at_plain_and_percent():
    facts = values_at(T, [OUT, SHARE], ["2032/2033"])
    assert [f.sentence for f in facts] == [
        "In the gadget report file, Widget output (MWh) shipped for 2032/2033 is 130.25.",
        "In the gadget report file, Share lost (%) for 2032/2033 is 50.00% (stored as 0.5)."]
    assert facts[1].value == 50.0
    assert facts[1].refs[0].row == 3
    assert facts[1].refs[0].field == "D"
    assert facts[1].refs[0].file == "src1"


def test_values_at_blank_cell_is_said_blank():
    fact = one(values_at(T, [CRATES], ["2032/2033"]))
    assert fact.sentence == "In the gadget report file, Crate count is blank for 2032/2033."
    assert fact.value is None


def test_values_at_label_in_other_written_form():
    fact = one(values_at(T, [OUT], ["32/33"]))
    assert fact.value == 130.25
    assert fact.refs[0].row == 3


def test_values_at_unknown_label():
    fact = one(values_at(T, [OUT], ["2040/2041"]))
    assert fact.sentence == "In the gadget report file, no row is labelled 2040/2041."
    assert fact.refs[0].row is None


def test_values_at_unit_word_added_only_when_not_in_title():
    assert one(values_at(T, [CRATES], ["2031/2032"])).sentence.endswith("is 4.")
    kwh = Column(2, "C", "Wasted", False, "kWh")
    assert one(values_at(T, [kwh], ["2031/2032"])).sentence.endswith("is 20000 kWh.")


def test_values_at_writes_whole_cells_without_decimals_and_other_cells_with_two():
    assert one(values_at(T, [WASTE], ["2031/2032"])).sentence.endswith("is 20000.")
    assert one(values_at(T, [OUT], ["2031/2032"])).sentence.endswith("is 120.50.")
    odd = Table("k", ("t",), "S", (OUT,), (Row("31/32", 2, (None, 3.004)),), None, 2)
    assert one(values_at(odd, [OUT], ["31/32"])).sentence.endswith("is 3.00.")


def test_values_at_gives_a_stored_fraction_as_stored_as():
    share = Column(1, "B", "Share lost (%)", True, None)
    small = Table("k", ("t",), "S", (share,), (Row("31/32", 2, (None, 0.0076)),), None, 2)
    assert one(values_at(small, [share], ["31/32"])).sentence.endswith("is 0.76% (stored as 0.0076).")
    assert "stored fraction" not in one(values_at(small, [share], ["31/32"])).sentence


# ---------------------------------------------------------------- changes

def test_changes_rise():
    fact = one(changes(T, [OUT], "2031/2032", "2032/2033"))
    assert fact.sentence == ("In the gadget report file, Widget output (MWh) shipped went from 120.50 (2031/2032) to "
                             "130.25 (2032/2033): rose, +9.75, +8.09% relative to 2031/2032.")
    assert fact.value == 9.75
    assert fact.note == "rose"


def test_changes_fall():
    fact = one(changes(T, [OUT], "2032/2033", "2034/2035"))
    assert "fell, -30.25, -23.22% relative to 2032/2033." in fact.sentence


def test_changes_no_difference_only_when_exactly_equal():
    fact = one(changes(T, [OUT], "2032/2033", "2033/2034"))
    assert "no difference, 0.00, 0.00% relative to 2032/2033." in fact.sentence
    assert fact.value == 0.0


def test_changes_tiny_difference_is_a_rise():
    tiny = Table("k", ("t",), "S", (OUT,), (Row("2031/2032", 2, (None, 1.0)),
                                            Row("2032/2033", 3, (None, 1.0000001))), None, 3)
    assert one(changes(tiny, [OUT], "2031/2032", "2032/2033")).note == "rose"


def test_changes_percent_column_in_percentage_points():
    fact = one(changes(T, [SHARE], "2031/2032", "2034/2035"))
    assert fact.sentence == ("In the gadget report file, Share lost (%) went from 25.00% (2031/2032) to 75.00% "
                             "(2034/2035): rose, +50.00 percentage points, +200.00% relative to 2031/2032.")
    assert fact.value == 50.0
    assert fact.unit == "pp"


def test_changes_blank_cell():
    fact = one(changes(T, [CRATES], "2031/2032", "2032/2033"))
    assert fact.value is None
    assert "Crate count is blank for 2032/2033" in fact.sentence


def test_changes_from_zero_has_no_relative_value():
    fact = one(changes(SHORT, [OUT], "32/33", "31/32"))
    assert "rose, +60, the relative change is undefined because the first value is zero." in fact.sentence


def test_changes_of_whole_cells_are_written_without_decimals():
    fact = one(changes(T, [WASTE], "2031/2032", "2034/2035"))
    assert fact.sentence == ("In the gadget report file, Widget output (kWh) wasted went from 20000 (2031/2032) to "
                             "10000 (2034/2035): fell, -10000, -50.00% relative to 2031/2032.")
    mixed = one(changes(T, [OUT], "2033/2034", "2034/2035"))
    assert "went from 130.25 (2033/2034) to 100 (2034/2035): fell, -30.25, -23.22%" in mixed.sentence


def test_changes_missing_row_facts():
    facts = changes(T, [OUT], "2031/2032", "2040/2041")
    assert [f.sentence for f in facts] == ["In the gadget report file, no row is labelled 2040/2041."]


def test_changes_one_fact_per_column_with_refs_of_both_rows():
    facts = changes(T, [OUT, SHARE], "2031/2032", "2032/2033")
    assert len(facts) == 2
    assert [r.row for r in facts[0].refs] == [2, 3]


def test_changes_summary_combines_multiple_columns_with_primary_keys_and_refs():
    summary = changes_summary(T, [OUT, WASTE, SHARE], "2031/2032", "2034/2035")
    assert summary is not None
    assert summary.sentence == (
        "In the gadget report file, from 2031/2032 to 2034/2035: "
        "Widget output (MWh) shipped fell (-20.50, -17.01%); "
        "Widget output (kWh) wasted fell (-10000, -50.00%); "
        "Share lost (%) rose (+50.00 percentage points, +200.00%)."
    )
    assert summary.keys == ("-17.01", "-50.00", "50.00")
    assert [(r.row, r.field) for r in summary.refs] == [(2, "B"), (5, "B"), (2, "C"), (5, "C"), (2, "D"), (5, "D")]


def test_changes_summary_handles_zero_base_and_requires_two_valid_columns():
    zero_table = Table("z", ("depot",), "S", (OUT, SHARE), (
        Row("2031/2032", 2, (None, 0.0, None, 0.0)),
        Row("2032/2033", 3, (None, 40.0, None, 0.15)),
    ), None, 3)
    summary = changes_summary(zero_table, [OUT, SHARE], "2031/2032", "2032/2033")
    assert summary is not None
    assert summary.sentence == (
        "In the depot file, from 2031/2032 to 2032/2033: "
        "Widget output (MWh) shipped rose (+40); "
        "Share lost (%) rose (+15.00 percentage points)."
    )
    assert summary.keys == ("40", "15.00")
    assert changes_summary(T, [OUT], "2031/2032", "2032/2033") is None
    assert changes_summary(T, [OUT, CRATES], "2031/2032", "2032/2033") is None
    assert changes_summary(T, [OUT, SHARE], "2031/2032", "2099/2100") is None


# ---------------------------------------------------------------- ratio

def test_ratio_matches_periods_across_label_forms():
    fact = one(ratio(T, OUT, SHORT, OUT, "2031/2032", "31/32", False))
    assert fact.value == 2.01
    assert fact.refs[0].file == "src1"
    assert fact.refs[1].file == "src2"
    assert fact.sentence == ("Widget output (MWh) shipped (in the gadget report file, 2031/2032) is 120.50 and Widget "
                             "output (MWh) shipped (in the other file, 31/32) is 60, so the first divided by "
                             "the second is 2.01.")


def test_ratio_as_percent():
    fact = one(ratio(T, OUT, SHORT, OUT, "2031/2032", "31/32", True))
    assert fact.value == 200.83
    assert fact.unit == "%"
    assert fact.sentence.endswith("so the first is 200.83% of the second.")


def test_ratio_second_label_not_given_matches_by_period():
    fact = one(ratio(T, OUT, SHORT, OUT, "2031/2032", None, False))
    assert fact.refs[1].row == 2


def test_ratio_zero_denominator():
    fact = one(ratio(T, OUT, SHORT, OUT, "2032/2033", "32/33", False))
    assert fact.value is None
    assert fact.sentence == "The ratio for 2032/2033 and 32/33 is undefined: Widget output (MWh) shipped is zero."


def test_ratio_blank_cell():
    fact = one(ratio(T, OUT, SHORT, OUT, "2033/2034", "33/34", False))
    assert fact.value is None
    assert fact.sentence.endswith("cannot be computed: Widget output (MWh) shipped is blank.")


def test_ratio_missing_row_in_either_table():
    first = one(ratio(T, OUT, SHORT, OUT, "2040/2041", "31/32", False))
    assert first.sentence == "In the gadget report file, no row is labelled 2040/2041."
    second = one(ratio(T, OUT, SHORT, OUT, "2031/2032", "39/40", False))
    assert second.sentence == "In the other file, no row is labelled 39/40."


# ---------------------------------------------------------------- product

def test_product_without_a_written_unit_has_no_unit_and_says_what_it_is_a_product_of():
    fact = one(product(T, OUT, SHARE, "2034/2035"))
    assert fact.value == 75.0
    assert fact.unit == ""
    assert fact.sentence == ("In the gadget report file, for 2034/2035, Widget output (MWh) shipped (100) multiplied "
                             "by Share lost (%) (stored as 0.75) is 75.00 (the product of the column in MWh and the "
                             "fraction; no unit is stated for the result).")


def test_product_takes_the_unit_the_part_wrote_not_the_unit_of_the_column():
    kva = Column(1, "B", "Demand (kVA)", False, "kVA")
    share = Column(2, "C", "Share lost (%)", True, None)
    table = Table("k", ("t",), "S", (kva, share), (Row("31/32", 2, (None, 1000.0, 0.5)),), None, 2)
    fact = one(product(table, kva, share, "31/32", "kW"))
    assert fact.value == 500.0 and fact.unit == "kW"
    assert fact.sentence.endswith("is 500.00 kW.")
    assert "kVA" not in fact.sentence.split(" is ")[-1]


def test_product_in_a_unit_that_is_no_power_keeps_the_product_and_writes_the_unit():
    fact = one(product(T, OUT, SHARE, "2034/2035", "crates"))
    assert fact.value == 75.0 and fact.sentence.endswith("is 75.00 crates.")


def test_product_of_two_plain_columns_with_no_unit_says_it_is_the_product_of_the_two():
    fact = one(product(T, OUT, CRATES, "2031/2032"))
    assert fact.value == 482.0 and fact.unit == ""
    assert fact.sentence.endswith("is 482.00 (the product of the two columns; no unit is stated for the result).")


def test_product_blank_and_missing():
    assert one(product(T, OUT, CRATES, "2032/2033")).value is None
    assert one(product(T, OUT, CRATES, "2040/2041")).sentence.endswith("no row is labelled 2040/2041.")


# ---------------------------------------------------------------- gap

def test_gap_converts_to_output_unit():
    fact = one(gap(T, OUT, WASTE, "2031/2032", "MWh"))
    assert fact.value == 100.5
    assert fact.unit == "MWh"
    assert fact.sentence == ("In the gadget report file, for 2031/2032, Widget output (MWh) shipped is 120.50 MWh and "
                             "Widget output (kWh) wasted is 20.00 MWh: the gap is 100.50 MWh, 83.40% of Widget "
                             "output (MWh) shipped.")


def test_gap_in_kwh():
    fact = one(gap(T, OUT, WASTE, "2034/2035", "kWh"))
    assert fact.value == 90000.0
    assert "Widget output (MWh) shipped is 100000.00 kWh and" in fact.sentence
    assert "wasted is 10000.00 kWh: the gap is 90000.00 kWh, 90.00% of" in fact.sentence


def test_gap_without_output_unit_uses_column_values_as_they_are():
    fact = one(gap(T, OUT, WASTE, "2034/2035", None))
    assert fact.value == -9900.0


def test_gap_blank_and_zero_big():
    assert one(gap(T, OUT, WASTE, "2033/2034", "MWh")).value is None
    zero = Table("k", ("t",), "S", (OUT, WASTE), (Row("2031/2032", 2, (None, 0.0, 0.0)),), None, 2)
    fact = one(gap(zero, OUT, WASTE, "2031/2032", "MWh"))
    assert fact.value == 0.0
    assert "undefined because that value is zero" in fact.sentence


# ---------------------------------------------------------------- pooled_share and label_range

def test_label_range_inclusive_in_table_order():
    assert label_range(T, "2032/2033", "2034/2035") == ["2032/2033", "2033/2034", "2034/2035"]


def test_label_range_single_reversed_and_unknown():
    assert label_range(T, "2031/2032", "2031/2032") == ["2031/2032"]
    assert label_range(T, "2033/2034", "2032/2033") == ["2032/2033", "2033/2034"]
    assert label_range(T, "2031/2032", "2040/2041") == []


def test_pooled_share_against_simple_mean():
    fact = one(pooled_share(T, OUT, CRATES, SHARE, label_range(T, "2031/2032", "2032/2033")))
    assert fact.value == 96.68
    assert fact.sentence == ("In the gadget report file, over 2 periods (2031/2032 to 2032/2033), Widget output (MWh) "
                             "shipped sums to 120.50 and Crate count to 4.00, a pooled share of 96.68% of Widget "
                             "output (MWh) shipped (1 of the 2 periods have both values); the simple mean of Share "
                             "lost (%) over 2 periods is 37.50%, which differs from the pooled share by +59.18 "
                             "percentage points.")


def test_pooled_share_first_and_last_label_both_count():
    full = one(pooled_share(T, OUT, WASTE, SHARE, ["2031/2032", "2032/2033", "2033/2034", "2034/2035"]))
    inner = one(pooled_share(T, OUT, WASTE, SHARE, ["2032/2033", "2033/2034"]))
    big = 120.5 + 130.25 + 100.0
    assert full.value == round(100 * (big - 60000.0) / big, 2)
    assert "over 4 periods (2031/2032 to 2034/2035)" in full.sentence
    assert "over 2 periods (2032/2033 to 2033/2034)" in inner.sentence


def test_pooled_share_keeps_table_order_whatever_the_given_order():
    fact = one(pooled_share(T, OUT, CRATES, SHARE, ["2034/2035", "2033/2034"]))
    assert "(2033/2034 to 2034/2035)" in fact.sentence
    assert fact.value == round(100 * ((130.25 + 100.0) - 16.0) / (130.25 + 100.0), 2)


def test_pooled_share_single_period_and_unknown():
    assert "over 1 periods (2031/2032)" in one(pooled_share(T, OUT, CRATES, SHARE, ["2031/2032"])).sentence
    assert one(pooled_share(T, OUT, CRATES, SHARE, ["2040/2041"])).value is None


def test_pooled_share_zero_sum():
    fact = one(pooled_share(SHORT, OUT, OUT, OUT, ["32/33"]))
    assert fact.value is None
    assert "is zero or missing" in fact.sentence


# ---------------------------------------------------------------- extremes

def test_extremes_ties_name_every_label():
    fact = one(extremes(T, OUT, "max", None))
    assert fact.value == 130.25
    assert fact.note == "2032/2033, 2033/2034"
    assert [r.row for r in fact.refs] == [3, 4]
    assert fact.sentence == ("In the gadget report file, the highest Widget output (MWh) shipped is 130.25, in "
                             "2032/2033, 2033/2034 (2 periods are tied); 4 periods have a value.")


def test_extremes_min_single_label():
    fact = one(extremes(T, OUT, "min", None))
    assert fact.value == 100.0
    assert fact.note == "2034/2035"
    assert "tied" not in fact.sentence


def test_extremes_ignore_blank_and_say_how_many():
    fact = one(extremes(T, WASTE, "min", None))
    assert fact.value == 10000.0
    assert fact.sentence.endswith("; 3 periods have a value and 1 are blank.")


def test_extremes_unit_conversion():
    fact = one(extremes(T, WASTE, "max", "MWh"))
    assert fact.value == 30.0
    assert fact.unit == "MWh"
    assert "is 30.00 MWh, in 2032/2033" in fact.sentence


def test_extremes_percent_shown_as_percent():
    fact = one(extremes(T, SHARE, "max", None))
    assert fact.value == 75.0
    assert fact.unit == "%"
    assert "is 75.00%, in 2034/2035" in fact.sentence


def test_extremes_no_values():
    empty = Table("k", ("t",), "S", (OUT,), (Row("31/32", 2, (None, None)),), None, 2)
    assert one(extremes(empty, OUT, "max", None)).value is None


# ---------------------------------------------------------------- screen

def test_screen_strictly_above_excludes_the_threshold_value():
    fact = one(screen(T, [(OUT, ">", 130.25)]))
    assert fact.value == 0
    assert "0 of 4 periods qualify" in fact.sentence
    assert ": none." in fact.sentence


def test_screen_at_least_includes_the_threshold_value():
    fact = one(screen(T, [(OUT, ">=", 130.25)]))
    assert fact.value == 2
    assert fact.note == "2032/2033, 2033/2034"
    assert "(Widget output (MWh) shipped >= 130.25)" in fact.sentence


def test_screen_strictly_below_and_at_most_at_the_boundary():
    below = one(screen(T, [(OUT, "<", 100.0)]))
    at_most = one(screen(T, [(OUT, "<=", 100.0)]))
    assert below.value == 0
    assert at_most.value == 1
    assert at_most.note == "2034/2035"


def test_screen_percent_threshold_is_the_stored_fraction_shown_as_percent():
    fact = one(screen(T, [(SHARE, ">", 0.25)]))
    assert fact.note == "2032/2033, 2034/2035"
    assert "(Share lost (%) > 25.00%)" in fact.sentence
    assert "strictly" not in fact.sentence and "at least" not in fact.sentence


def test_screen_writes_whole_thresholds_without_decimals_and_every_operator_as_a_symbol():
    for op in (">", ">=", "<", "<="):
        assert f"(Crate count {op} 5)" in one(screen(T, [(CRATES, op, 5.0)])).sentence
    assert "(Crate count > 5.50)" in one(screen(T, [(CRATES, ">", 5.5)])).sentence


def test_screen_blank_never_qualifies_and_is_counted():
    fact = one(screen(T, [(CRATES, "<=", 100.0)]))
    assert fact.note == "2031/2032, 2033/2034, 2034/2035"
    assert fact.sentence.endswith("4 periods were tested; 1 has a blank in a tested column and cannot qualify.")


def test_screen_blank_in_either_of_two_conditions():
    fact = one(screen(T, [(CRATES, ">=", 0.0), (WASTE, ">=", 0.0)]))
    assert fact.note == "2031/2032, 2034/2035"
    assert "2 have a blank" in fact.sentence


def test_screen_conditions_must_all_hold_and_refs_cover_each():
    fact = one(screen(T, [(OUT, ">=", 120.5), (SHARE, "<", 0.5)]))
    assert fact.note == "2031/2032, 2033/2034"
    assert [(r.row, r.field) for r in fact.refs] == [(2, "B"), (2, "D"), (4, "B"), (4, "D")]


def test_screen_unknown_operator():
    with pytest.raises(ValueError):
        screen(T, [(OUT, "!=", 1.0)])


# ---------------------------------------------------------------- coverage

def test_coverage_summary_and_blank_counts():
    facts = coverage(T)
    assert facts[0].value == 4
    assert facts[0].sentence == ("In the gadget report file, 4 of 4 labelled rows hold at least one value, from "
                                 "2031/2032 (row 2) to 2034/2035 (row 5); the data end at row 5 while the declared "
                                 "dimension A1:E9 reaches row 9 and the sheet holds rows up to 7.")
    assert facts[1].value == 2
    assert facts[1].sentence == ("In the gadget report file, blank cells among the 4 labelled rows, by column: "
                                 "Widget output (kWh) wasted: 1; Crate count: 1.")


def test_coverage_no_extent_beyond_data_and_no_blanks():
    full = Table("k", ("t",), "S", (OUT,), (Row("31/32", 2, (None, 1.0)), Row("32/33", 3, (None, 2.0))), "A1:B3", 3)
    facts = coverage(full)
    assert facts[0].sentence == ("In the t file, 2 of 2 labelled rows hold at least one value, from 31/32 (row 2) "
                                 "to 32/33 (row 3).")
    assert facts[1].value == 0
    assert facts[1].sentence == "In the t file, no labelled row has a blank cell."


def test_coverage_counts_only_populated_rows_as_populated():
    sparse = Table("k", ("t",), "S", (OUT,), (Row("31/32", 2, (None, 1.0)), Row("32/33", 3, (None, None))),
                   None, 3)
    assert coverage(sparse)[0].value == 1


def test_coverage_dimension_equal_to_data_is_not_mentioned():
    same = Table("k", ("t",), "S", (OUT,), (Row("31/32", 2, (None, 1.0)),), "A1:B2", 2)
    assert "dimension" not in coverage(same)[0].sentence


def test_coverage_no_rows():
    none = Table("k", ("t",), "S", (OUT,), (), None, 1)
    assert one(coverage(none)).value == 0


# ---------------------------------------------------------------- row summary

def test_row_summary_of_the_first_row_gives_label_row_place_filled_columns_and_years():
    fact = one(row_summary(T, "2031/2032"))
    assert fact.sentence == ("In the gadget report file, the label 2031/2032 is on sheet row 2, the first of 4 labelled "
                             "rows, and 4 of 4 columns hold a value there; its start year is 2031 and its end year "
                             "is 2032.")
    assert fact.value == 4 and (fact.refs[0].file, fact.refs[0].row) == ("src1", 2)


def test_row_summary_counts_only_the_columns_that_hold_a_value():
    fact = one(row_summary(T, "2032/2033"))
    assert "number 2 of 4 labelled rows, and 3 of 4 columns hold a value there" in fact.sentence
    last = one(row_summary(T, "2034/2035"))
    assert "the last of 4 labelled rows" in last.sentence


def test_row_summary_reads_a_label_written_in_another_form():
    fact = one(row_summary(SHORT, "2033/2034"))
    assert fact.sentence == ("In the other file, the label 33/34 is on sheet row 4, the last of 3 labelled rows, "
                             "and 0 of 1 columns hold a value there; its start year is 2033 and its end year is 2034.")


def test_row_summary_says_nothing_of_months_and_gives_no_conclusion():
    sentence = one(row_summary(T, "2031/2032")).sentence
    assert "month" not in sentence and "covers" not in sentence
    assert one(row_summary(T, "2040/2041")).sentence == "In the gadget report file, no row is labelled 2040/2041."


def test_row_summary_of_a_label_that_is_no_period_names_no_years():
    odd = Table("k", ("t",), "S", (OUT,), (Row("total", 2, (None, 5.0)),), None, 2)
    assert one(row_summary(odd, "total")).sentence.endswith("and 1 of 1 columns hold a value there.")


def test_row_summary_of_a_plain_calendar_year_gives_its_year():
    years = Table("k", ("t",), "S", (OUT,), (Row("2031", 2, (None, 5.0)), Row("2032", 3, (None, 6.0))), None, 3)
    assert one(row_summary(years, "2032")).sentence == (
        "In the t file, the label 2032 is on sheet row 3, the last of 2 labelled rows, and 1 of 1 columns hold a "
        "value there; its year is 2032.")


# ---------------------------------------------------------------- text in a numeric column

COUNT = Column(2, "C", "Crate count", False, None)
TEXTY = Table("k", ("t",), "S", (OUT, COUNT), (
    Row("2031/2032", 2, (None, 5.0, None)), Row("2032/2033", 3, (None, None, None), ((1, "n/a"),)),
    Row("2033/2034", 4, (None, 7.0, 3.0))), None, 4)


def test_a_cell_with_text_is_non_numeric_and_an_empty_cell_is_blank():
    assert one(values_at(TEXTY, [OUT], ["2032/2033"])).sentence == (
        "In the t file, Widget output (MWh) shipped is non-numeric for 2032/2033: the cell holds the text 'n/a'.")
    assert one(values_at(TEXTY, [COUNT], ["2031/2032"])).sentence == "In the t file, Crate count is blank for 2031/2032."


def test_changes_ratios_products_and_gaps_say_which_way_a_cell_has_no_number():
    assert "Widget output (MWh) shipped is non-numeric for 2032/2033, so no change" in one(
        changes(TEXTY, [OUT], "2031/2032", "2032/2033")).sentence
    assert "Crate count is blank for 2031/2032, so no change" in one(
        changes(TEXTY, [COUNT], "2031/2032", "2033/2034")).sentence
    assert one(product(TEXTY, OUT, COUNT, "2032/2033")).sentence.endswith("Widget output (MWh) shipped is non-numeric.")
    assert one(product(TEXTY, COUNT, OUT, "2031/2032")).sentence.endswith("Crate count is blank.")
    assert one(ratio(TEXTY, OUT, TEXTY, COUNT, "2032/2033", None, False)).sentence.endswith(
        "Widget output (MWh) shipped is non-numeric.")


def test_coverage_counts_blank_and_non_numeric_cells_apart():
    sentence = coverage(TEXTY)[1].sentence
    assert sentence == ("In the t file, blank cells among the 3 labelled rows, by column: Crate count: 2; non-numeric "
                        "cells, by column: Widget output (MWh) shipped: 1.")


# ---------------------------------------------------------------- ratio guards & mean (A3)

def test_ratio_refuses_percent_against_absolute_and_formats_percent_pair_as_percent():
    assert ratio(T, SHARE, T, OUT, "2031/2032", None, True) == []
    assert ratio(T, OUT, T, SHARE, "2031/2032", None, False) == []
    other_share = Column(2, "C", "Target share (%)", True, None)
    table = Table("k", ("t",), "S", (SHARE, other_share), (Row("2031/2032", 2, (None, None, 0.15, 0.30)),), None, 2)
    fact = one(ratio(table, SHARE, table, other_share, "2031/2032", None, False))
    assert fact.value == 2.0 and "30.00%" in fact.sentence and "15.00%" in fact.sentence
    assert "0.3" not in fact.sentence and "0.15" not in fact.sentence


def test_mean_computes_simple_average_for_percent_and_plain_columns():
    pct = one(mean(T, SHARE, ["2031/2032", "2032/2033", "2033/2034", "2034/2035"]))
    assert pct.value == 43.75 and pct.unit == "%"
    assert "43.75%" in pct.sentence and "4 periods (2031/2032 to 2034/2035)" in pct.sentence
    partial = one(mean(T, CRATES, ["2031/2032", "2032/2033", "2033/2034"]))
    assert partial.value == 6.0 and "(2 of the 3 periods have a value)" in partial.sentence
    assert one(mean(T, SHARE, ["2040/2041"])).value is None
    blank_table = Table("k", ("t",), "S", (SHARE,), (Row("2031/2032", 2, (None, None, None, None)),), None, 2)
    assert one(mean(blank_table, SHARE, ["2031/2032"])).value is None
