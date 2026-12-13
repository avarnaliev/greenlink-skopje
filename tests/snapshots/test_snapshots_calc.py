"""The arithmetic of the snapshots family: rounding at the end, the base of a percentage, the unit of a proxy."""

from decimal import Decimal

from genai_skopje.snapshots.calc import fmt, per_unit, percent_change, percent_text, signed


def test_a_value_is_rounded_once_at_the_end_to_the_decimals() -> None:
    assert fmt(Decimal("2.345678"), 2) == "2.35"
    assert fmt(Decimal("2"), 2) == "2.00"
    assert fmt(Decimal("5"), 2, whole_ok=True) == "5"
    assert fmt(Decimal("5.5"), 2, whole_ok=True) == "5.50"


def test_a_value_exactly_halfway_is_followed_by_its_exact_text() -> None:
    assert fmt(Decimal("0.125"), 2) == "0.12 (exactly 0.125)"
    assert fmt(Decimal("0.135"), 2) == "0.14 (exactly 0.135)"
    assert fmt(Decimal("0.124"), 2) == "0.12"


def test_the_percentage_uses_the_earlier_value_as_its_base() -> None:
    assert percent_change(Decimal(200), Decimal(150)) == Decimal(-25)
    assert percent_text(Decimal(150), Decimal(200), 2) == "+33.33%"
    assert percent_text(Decimal(50), Decimal(50), 2) == "0.00%"


def test_there_is_no_percentage_from_a_zero_base() -> None:
    assert percent_change(Decimal(0), Decimal(5)) is None
    assert percent_text(Decimal(0), Decimal(0), 2) is None


def test_a_difference_has_a_sign_unless_it_is_zero() -> None:
    assert signed(Decimal(5), 2, True) == "+5"
    assert signed(Decimal(-5), 2, True) == "-5"
    assert signed(Decimal(0), 2, True) == "0"
    assert signed(Decimal(0), 2) == "0.00"


def test_the_unit_of_an_area_times_a_rate_has_no_area_in_it() -> None:
    assert per_unit("kWh/m²/yr") == "kWh/yr"
    assert per_unit("kg/m2") == "kg"


def test_a_difference_that_rounds_to_zero_never_prints_a_sign() -> None:
    assert signed(Decimal("-0.001"), 2) == "0.00"
    assert signed(Decimal("0.004"), 2) == "0.00"
    assert signed(Decimal("-0.006"), 2) == "-0.01"
    assert percent_text(Decimal(100000), Decimal("99999.99"), 2) == "0.00%"


def test_fmt_signed_and_percent_handle_80_digit_decimals_without_invalid_operation() -> None:
    huge = Decimal("9" * 80)
    assert fmt(huge, 2) == ("9" * 80) + ".00"
    assert fmt(huge, 2, whole_ok=True) == "9" * 80
    assert fmt(Decimal("9" * 80 + ".125"), 2) == ("9" * 80) + ".12 (exactly " + ("9" * 80) + ".125)"
    assert signed(huge, 2) == "+" + ("9" * 80) + ".00"
    assert signed(Decimal("-" + "9" * 80), 2) == "-" + ("9" * 80) + ".00"
    assert percent_text(huge, huge, 2) == "0.00%"
    assert percent_change(huge, huge + Decimal("1" + "0" * 78)) is not None
