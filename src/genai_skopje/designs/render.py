"""Number formats and the Fact builder of the designs facts.

A cell is shown as it is stored: a workbook number as the shortest text that reads back the same float (2.405, not
2.4049999999999998), a CSV value as written. A figure derived by the program is rounded to the decimals the Context asks
(or words.toml gives) with exactly that many digits; a difference between stored values keeps at least as many decimals as
the more precise of the two; a percent has the derived decimals and a "%" sign; a count is an integer; there are no
thousands separators; a list of settings reads `1, 4, 6, 8`.
"""

from collections.abc import Sequence
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation

from genai_skopje.designs.load import Catalogue
from genai_skopje.designs.words import words
from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.readers.xlsx import number_text


def fact(name: str, sentence: str, refs: Sequence[RowRef] = (), keys: Sequence[str] = ()) -> Fact:
    """A fact: `sentence` is the whole statement, `keys` (at most four) are values written in it exactly as shown."""
    return Fact("overview", name, keys[0] if keys else sentence, "", tuple(refs), "", sentence, tuple(keys[:4]))


def native(value: float) -> str:
    """The shortest text that reads back the same float; a whole number without ".0"."""
    return number_text(float(value))


def _decimal(text: str) -> Decimal | None:
    try:
        return Decimal(text.strip().replace(",", "."))
    except InvalidOperation:
        return None


def decimals_of(text: str) -> int:
    """The digits after the decimal point of a number as written (an exponent is taken into account)."""
    found = _decimal(text)
    if found is None:
        return 0
    exponent = found.as_tuple().exponent
    return -exponent if isinstance(exponent, int) and exponent < 0 else 0


def fixed(value: float | Decimal, decimals: int) -> str:
    """A number with exactly `decimals` digits (half up), no separators; a rounded minus zero has no sign."""
    number = value if isinstance(value, Decimal) else Decimal(repr(float(value)))
    try:
        shown = number.quantize(Decimal(1).scaleb(-decimals), ROUND_HALF_UP)
    except InvalidOperation:
        shown = number.quantize(Decimal(1).scaleb(-words().max_decimals), ROUND_HALF_UP)
    text = f"{shown:f}"
    return text[1:] if text.startswith("-") and not text.strip("-0.") else text


def percent(ratio: float, decimals: int) -> str:
    """A share (1 = 100 %) as a percentage with exactly `decimals` digits."""
    return f"{fixed(ratio * 100, decimals)}%"


def difference(first: str, second: str, asked: int | None) -> str:
    """first - second for two numbers as written: exact decimal arithmetic, with at least as many decimals as the more
    precise of the two, and at least those the Context asked."""
    a, b = _decimal(first), _decimal(second)
    if a is None or b is None:
        return ""
    digits = max(decimals_of(first), decimals_of(second), asked or 0)
    return fixed(a - b, digits)


def listing(items: Sequence[str], limit: int) -> str:
    """The items joined by commas; over `limit`, the first ones and how many more."""
    if len(items) <= limit:
        return ", ".join(items)
    return f"{', '.join(items[:limit])} and {len(items) - limit} more"


def plural(count: int, one: str, many: str | None = None) -> str:
    return f"{count} {one if count == 1 else (many or one + 's')}"


def label(catalogue: Catalogue, name: str) -> str:
    """A variable with its catalogue description: `R1 (Yield Rate)`; the name alone without a description."""
    found = catalogue.by_name.get(name)
    return f"{name} ({found.description})" if found and found.description else name


def span_text(numbers: Sequence[int], show) -> str:
    """Consecutive numbers as `first to last`, the others one by one: `G to Z, AB`; `show` writes a number."""
    out, start, previous = [], None, None
    for number in sorted(numbers):
        if previous is not None and number == previous + 1:
            previous = number
            continue
        if start is not None:
            out.append(show(start) if start == previous else f"{show(start)} to {show(previous)}")
        start = previous = number
    if start is not None:
        out.append(show(start) if start == previous else f"{show(start)} to {show(previous)}")
    return ", ".join(out)
