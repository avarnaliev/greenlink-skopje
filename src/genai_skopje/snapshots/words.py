"""The general words of the snapshots family (1.12.2026, experiment): quantity and structure words that choose the kind
of fact for a part of a question, read in the program. Every entry is a general English word or a short general phrase,
in its base form (a plural "s" is folded away on both sides). Nothing here is a word of one question or one data set."""

import re

_TOKEN = re.compile(r"[^\W\d_]+")
_MIN_FOLD = 4

CATEGORIES: dict[str, tuple[str, ...]] = {
    "count": ("count", "how many", "number of", "listed"),
    "total": ("total", "sum", "subtotal", "add", "adding", "added"),
    "average": ("average", "mean"),
    "high": ("highest", "largest", "top", "peak", "most", "biggest", "maximum", "greatest", "larger"),
    "low": ("lowest", "smallest", "least", "minimum", "fewest", "bottom", "smaller"),
    "change": ("change", "difference", "percentage", "percent", "increase", "decrease", "compare", "compared",
               "comparison"),
    "date": ("date", "calendar"),
    "blank": ("blank", "empty", "missing", "unpopulated", "null", "lack", "lacks"),
    "unit": ("unit", "convert", "conversion"),
    "geo": ("map", "geometry", "geometrie", "feature", "polygon", "coordinate"),
    "populated": ("populated", "populate"),
    "proxy": ("proxy", "annualised", "annualized", "annual"),
    "cohort": ("common", "cohort", "in all"),
    "all": ("all", "every", "each"),
}
# "no" followed within a few words by a word for a stored value: "has no <column> value" (an empty cell).
_NO_VALUE = re.compile(r"\bno\b(?:\s+\w+){0,3}\s+(?:value|values|entry|entries|data)\b", re.IGNORECASE)
# A physical unit named in a text: a unit word, or a short unit symbol written right after a number.
_UNIT_WORD = re.compile(r"(?<![\w/])(?:kg|kwh|mwh|gwh|twh|kj|mj|gj|ha|km|km²|km2|m²|m2|tonnes?|tons?|litres?|liters?|"
                        r"grams?|kilograms?|joules?|metres?|meters?|watts?)(?![\w])", re.IGNORECASE)
_UNIT_AFTER_NUMBER = re.compile(r"\d\s*(?:t|g|j|l|m|mm|cm|w)(?![\w])", re.IGNORECASE)
# Words that join two row labels into a range, as the words between the labels.
RANGE_JOINERS = ("through", "to", "until", "thru", "-", "–")
# Words that make a table's header words count (the quantity of the header): words of a header that are no unit.
UNIT_TOKENS = ("kwh", "mwh", "gwh", "kg", "m2", "m3", "km2", "ha", "yr", "year", "per")
AREA_WORDS = ("area", "floor", "size", "space", "square")
NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}


def fold(word: str) -> str:
    word = word.lower()
    return word[:-1] if len(word) > _MIN_FOLD and word.endswith("s") and not word.endswith("ss") else word


def tokens(text: str) -> list[str]:
    """The folded words of a text, in order."""
    return [fold(word) for word in _TOKEN.findall(text)]


def categories(text: str) -> frozenset[str]:
    """The categories of general words a text holds."""
    words = tokens(text)
    flat = " " + " ".join(words) + " "
    found = set()
    for name, entries in CATEGORIES.items():
        for entry in entries:
            parts = [fold(item) for item in entry.split()]
            if (len(parts) == 1 and parts[0] in words) or (len(parts) > 1 and f" {' '.join(parts)} " in flat):
                found.add(name)
                break
    if _NO_VALUE.search(text):
        found.add("blank")
    if _UNIT_WORD.search(text) or _UNIT_AFTER_NUMBER.search(text):
        found.add("unit")
    return frozenset(found)
