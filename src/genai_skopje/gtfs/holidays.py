"""Named holidays with a fixed date (family F01, 1.12.2026): "Christmas Eve" in a part is the date 12-24 of the year the
Context gives (or the one year the calendar covers). The lexicon is a setting ("MM-DD name", lower case); a holiday that
moves (it needs a calculation) is not in it. Nothing here knows a date of a feed.
"""

import re
from collections.abc import Iterable
from datetime import date

from genai_skopje.gtfs.entities import normalize

_ENTRY = re.compile(r"(\d{2})-(\d{2})\s+(.+)")


def _plain(text: str) -> str:
    """Lower case, the apostrophes taken out ("New Year's Day" and "New Years Day" are one name), one space between words."""
    return " ".join(normalize(text).lower().replace("'", "").split())


def holiday_dates(text: str, years: Iterable[int], lexicon: Iterable[str]) -> tuple[date, ...]:
    """The dates of the holidays `text` names whole (the longest name wins, never inside a longer one), in the order of
    the text, for each of `years`; an entry that is not "MM-DD name" or not a real day is left out."""
    names: dict[str, tuple[int, int]] = {}
    for entry in lexicon:
        match = _ENTRY.fullmatch(entry.strip())
        if match is None:
            continue
        month, day = int(match[1]), int(match[2])
        try:
            date(2000, month, day)
        except ValueError:
            continue
        names.setdefault(_plain(match[3]), (month, day))
    lowered = _plain(text)
    found: list[tuple[int, tuple[int, int]]] = []
    mask = [False] * len(lowered)
    for name in sorted(names, key=lambda item: (-len(item), item)):
        for match in re.finditer(rf"(?<!\w){re.escape(name)}(?!\w)", lowered):
            if any(mask[match.start():match.end()]):
                continue
            mask[match.start():match.end()] = [True] * (match.end() - match.start())
            found.append((match.start(), names[name]))
    ordered = [pair for _, pair in sorted(found)]
    return tuple(dict.fromkeys(date(year, month, day) for month, day in ordered for year in years
                               if _real(year, month, day)))


def _real(year: int, month: int, day: int) -> bool:
    try:
        date(year, month, day)
    except ValueError:
        return False
    return True
