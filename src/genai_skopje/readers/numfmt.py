"""The text a spreadsheet program shows for a number, by the cell's number format (package B1b, 15.11.2026).

Only the formats our sources use are shown: General, the built-in number formats 1-4, 9 and 10, and custom formats
of the grammar [#,##]0[.0...][%], which covers "0.0" and "#,##0.0" of the Train workbook. Any other format raises
NotShown; the reader then gives the stored value with a marker. Rounding is half up on the number as the program
holds it, 15 significant digits, so 2.675 shows as 2.68, as in the program; General too, to 11 significant digits.

Dates and times (the built-in formats 14-22 and 45-47, and any custom format of d, m, y, h and s) are shown as ISO
text whatever their pattern: 2026-06-23, 14:30:00, or both. The 1900 system shows serial 60 as 29 February 1900, as
the program does; the 1904 system counts from 1 January 1904. A negative serial, or a date outside 1900 (1904) to
9999, is not shown.
"""

import re
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Context, Decimal

GENERAL = "General"
# The built-in formats of ECMA-376 Part 1, 18.8.30, that we show.
BUILT_IN = {0: GENERAL, 1: "0", 2: "0.00", 3: "#,##0", 4: "#,##0.00", 9: "0%", 10: "0.00%",
            14: "mm-dd-yy", 15: "d-mmm-yy", 16: "d-mmm", 17: "mmm-yy", 18: "h:mm AM/PM", 19: "h:mm:ss AM/PM",
            20: "h:mm", 21: "h:mm:ss", 22: "m/d/yy h:mm", 45: "mm:ss", 46: "[h]:mm:ss", 47: "mmss.0"}
NOT_SHOWN = "format not shown"
OUT_OF_RANGE = "date out of range"
# Quoted text, an escaped character, a [colour] or [$-locale] section, and the AM/PM marks say nothing of whether a
# format is a date; [h], [mm], [ss] and the like are elapsed time (review, 15.11.2026: doubled letters too).
_NOT_DATE_PARTS = re.compile(r'"[^"]*"|\\.|\[(?!(?:h+|m+|s+)\])[^\]]*\]|am/pm|a/p')
_ELAPSED = re.compile(r"\[(?:h+|m+|s+)\]")
_SECONDS_A_DAY = 86400
# 1900 system: serial 1 is 1 January 1900, and serial 60 the 29 February 1900 the program shows though it never was;
# 1904 system: serial 0 is 1 January 1904 (ECMA-376 Part 1, 18.17.4.1).
_EPOCH_1900, _EPOCH_1904, _LEAP_DAY_1900 = date(1899, 12, 31), date(1904, 1, 1), 60
_LAST_DAY = date(9999, 12, 31)
_NUMBER = re.compile(r"(?P<thousands>#,##)?0(?:\.(?P<decimals>0+))?(?P<percent>%)?")
# General shows at most 11 significant digits in a cell of the default width.
_GENERAL_DIGITS = 11
_HELD_DIGITS = 15
_DIGITS_OF_ANY_FLOAT = 400


class NotShown(Exception):
    """The value cannot be shown as the program shows it; `marker` says why, for the cell's text."""

    def __init__(self, marker: str) -> None:
        super().__init__(marker)
        self.marker = marker


def display(value: float, code: str, date1904: bool = False) -> str:
    """The text shown for a stored number in a format; a date or a time as ISO text, 2026-06-23 or 14:30:00."""
    if code == GENERAL:
        return _general(value)
    match = _NUMBER.fullmatch(code)
    if match is None:
        return _date_time(value, code, date1904)
    if match["percent"]:
        value *= 100
    decimals = len(match["decimals"] or "")
    # A precision that holds any float's whole digits, so quantize never fails on a large number.
    rounded = Decimal(f"{value:.{_HELD_DIGITS}g}").quantize(Decimal(1).scaleb(-decimals), ROUND_HALF_UP,
                                                            Context(prec=_DIGITS_OF_ANY_FLOAT))
    text = f"{rounded:,.{decimals}f}" if match["thousands"] else f"{rounded:.{decimals}f}"
    return text + ("%" if match["percent"] else "")


def _date_time(value: float, code: str, date1904: bool) -> str:
    letters = _NOT_DATE_PARTS.sub("", code.lower())
    has_time = "h" in letters or "s" in letters
    has_date = "d" in letters or "y" in letters or ("m" in letters and not has_time)
    if not has_date and not has_time:
        raise NotShown(NOT_SHOWN)
    if value < 0:
        raise NotShown(OUT_OF_RANGE)
    # Shown to the nearest second; a time that rounds to midnight is the next day.
    total = int(Decimal(f"{value * _SECONDS_A_DAY:.{_HELD_DIGITS}g}").quantize(Decimal(1), ROUND_HALF_UP))
    if _ELAPSED.search(code.lower()):
        hours, rest = divmod(total, 3600)
        return f"{hours:02d}:{rest // 60:02d}:{rest % 60:02d}"
    days, seconds = divmod(total, _SECONDS_A_DAY)
    parts = [_day(days, date1904)] if has_date else []
    if has_time:
        parts.append(f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}")
    return " ".join(parts)


def _day(days: int, date1904: bool) -> str:
    if date1904:
        offset = days
        epoch = _EPOCH_1904
    elif days < 1:
        raise NotShown(OUT_OF_RANGE)
    elif days == _LEAP_DAY_1900:
        return "1900-02-29"
    else:
        epoch, offset = _EPOCH_1900, days - (days > _LEAP_DAY_1900)
    if offset > (_LAST_DAY - epoch).days:
        raise NotShown(OUT_OF_RANGE)
    return (epoch + timedelta(days=offset)).isoformat()


def _general(value: float) -> str:
    # Half up on the 15 digits the program holds, like the formats above, then 11 significant digits (review,
    # 15.11.2026: Python's own rounding of the binary value gave 0.12345678912 for 0.123456789125).
    held = Decimal(f"{value:.{_HELD_DIGITS}g}")
    if not held:
        return "0"
    rounded = held.quantize(Decimal(1).scaleb(held.adjusted() - _GENERAL_DIGITS + 1), ROUND_HALF_UP,
                            Context(prec=_DIGITS_OF_ANY_FLOAT)).normalize(Context(prec=_DIGITS_OF_ANY_FLOAT))
    exponent = rounded.adjusted()
    # Scientific notation where Python's "g" uses it: 11 or more digits before the point, or 5 zeros after it.
    if -4 <= exponent < _GENERAL_DIGITS:
        return f"{rounded:f}"
    mantissa = f"{rounded.scaleb(-exponent):f}"
    return f"{mantissa}E{'-' if exponent < 0 else '+'}{abs(exponent):02d}"
