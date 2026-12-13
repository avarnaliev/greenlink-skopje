"""The arithmetic of the snapshots family (1.12.2026, experiment): decimals, rounding at the end, percentage change with
the earlier period as the base. Values are Decimal, so the sums of the cells are exact and nothing is rounded before the
last step."""

from decimal import ROUND_FLOOR, ROUND_HALF_EVEN, Decimal, InvalidOperation, localcontext

HUNDRED = Decimal(100)
MAX_CALC_PREC = 1000


def _prec_for(*values: Decimal, extra: int = 0) -> int:
    width = max((max(value.adjusted(), 0) + len(value.as_tuple().digits) for value in values if value.is_finite()),
                default=0)
    return max(60, width + max(extra, 0) + 10)


def is_whole(value: Decimal) -> bool:
    if not value.is_finite():
        return False
    prec = _prec_for(value)
    if prec > MAX_CALC_PREC:
        return False
    with localcontext() as context:
        context.prec = prec
        try:
            return value == value.to_integral_value()
        except InvalidOperation:
            return False


def fmt(value: Decimal, decimals: int, whole_ok: bool = False) -> str:
    """The value rounded to `decimals` (half to even, as the usual tools of numbers do); a value without a fraction is
    written as an integer when `whole_ok` (counts and sums of whole cells). A value exactly halfway is followed by its
    exact text, so that nobody has to guess the direction of the rounding."""
    if not value.is_finite():
        return str(value)
    prec = _prec_for(value, extra=decimals)
    if prec > MAX_CALC_PREC:
        return format(value, "f")
    if whole_ok and is_whole(value):
        with localcontext() as context:
            context.prec = prec
            return format(value.to_integral_value() + 0, "f")
    quantum = Decimal(1).scaleb(-decimals)
    with localcontext() as context:
        context.prec = prec
        try:
            text = format(value.quantize(quantum, rounding=ROUND_HALF_EVEN), "f")
            scaled = value.scaleb(decimals)
            if scaled - scaled.to_integral_value(ROUND_FLOOR) == Decimal("0.5"):
                return f"{text} (exactly {format(value.normalize(), 'f')})"
            return text
        except InvalidOperation:
            return format(value, "f")


def signed(value: Decimal, decimals: int, whole_ok: bool = False) -> str:
    if not value.is_finite():
        return str(value)
    text = fmt(value, decimals, whole_ok)
    try:
        if Decimal(text.split(" ")[0]) == 0:
            return text.lstrip("+-")
    except InvalidOperation:
        return text
    return f"+{text}" if value > 0 else text


def percent_change(earlier: Decimal, later: Decimal) -> Decimal | None:
    """The change from `earlier` to `later` in percent of `earlier`; None when `earlier` is zero."""
    if not (earlier.is_finite() and later.is_finite()) or earlier == 0:
        return None
    prec = _prec_for(earlier, later)
    if prec > MAX_CALC_PREC:
        return None
    with localcontext() as context:
        context.prec = prec
        try:
            return (later - earlier) / earlier * HUNDRED
        except InvalidOperation:
            return None


def percent_text(earlier: Decimal, later: Decimal, decimals: int) -> str | None:
    change = percent_change(earlier, later)
    return None if change is None else f"{signed(change, decimals)}%"


def per_unit(unit: str) -> str:
    """The unit of an area times a rate per area: "kWh/m²/yr" gives "kWh/yr"."""
    for mark in ("/m²", "/m2"):
        unit = unit.replace(mark, "")
    return unit
