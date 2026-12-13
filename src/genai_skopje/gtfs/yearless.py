"""Dates written without a year (family F01, 30.11.2026, experiment): "5 December", "December 5th". The year comes, in
this order, from a sentence of the Context that gives one year ("The data is for 2026."), from the one year in which
the calendar of the feed covers that day, or else every year the calendar covers is a separate candidate, at most
`limit` dates in all. Dates with a year are the business of question_dates. Nothing here knows a date of a feed.
"""

import re
from datetime import date

from genai_skopje.answering.checks import _MONTHS
from genai_skopje.gtfs.facts import Feed

_NAMES = "|".join(sorted(_MONTHS, key=len, reverse=True))
_DAY = r"(?P<day>\d{1,2})(?:st|nd|rd|th)?(?!\d)"
_MONTH = rf"(?P<month>{_NAMES})(?![A-Za-z])\.?"
_NO_YEAR = r"(?!,?\s*\d{4}\b)"
_FORMS = (re.compile(rf"(?<![\w-])(?:the\s+)?{_DAY}(?:\s+of)?\s+{_MONTH}{_NO_YEAR}", re.IGNORECASE),
          re.compile(rf"(?<![\w-]){_MONTH}\s+{_DAY}{_NO_YEAR}", re.IGNORECASE))
_YEAR = re.compile(r"(?<![\d-])(?:19|20)\d{2}(?![\d-])")
_SENTENCES = re.compile(r"(?<=[.?!;])\s+|\n+")
_GTFS_DATE = re.compile(r"\d{8}")


def _days(text: str) -> list[tuple[int, int]]:
    """The (month, day) pairs written without a year, in order of mention, once each."""
    found: list[tuple[int, int, int]] = []
    for form in _FORMS:
        # A "may" in lower case is the verb, never the month.
        found += [(match.start(), _MONTHS[match["month"].lower()], int(match["day"])) for match in form.finditer(text)
                  if match["month"] != "may"]
    return list(dict.fromkeys((month, day) for _, month, day in sorted(found)))


def context_year(context: str) -> int | None:
    """The year a sentence of the Context gives alone ("The data is for 2026."); None when no sentence does, or when
    the sentences give different years."""
    years = set()
    for sentence in _SENTENCES.split(context):
        found = set(_YEAR.findall(sentence))
        if len(found) == 1:
            years.add(int(next(iter(found))))
    return next(iter(years)) if len(years) == 1 else None


def _covered_years(feed: Feed, month: int, day: int) -> list[int]:
    """The years in which a day of the feed's calendar (a calendar range or a date of calendar_dates) falls on it."""
    years: set[int] = set()
    for row in feed.rows("calendar"):
        start, end = row.get("start_date", ""), row.get("end_date", "")
        if _GTFS_DATE.fullmatch(start) and _GTFS_DATE.fullmatch(end):
            for year in range(int(start[:4]), int(end[:4]) + 1):
                try:
                    if start <= f"{year:04d}{month:02d}{day:02d}" <= end and date(year, month, day):
                        years.add(year)
                except ValueError:
                    continue
    for row in feed.rows("calendar_dates"):
        text = row.get("date", "")
        if _GTFS_DATE.fullmatch(text) and text[4:] == f"{month:02d}{day:02d}":
            years.add(int(text[:4]))
    return sorted(years)


def yearless_dates(question: str, context: str, feed: Feed | None, limit: int) -> list[date]:
    """The dates of `question` and `context` written without a year, with the year from the Context, else from the
    calendar of `feed` (None: not known yet); a day with no year to take is left out."""
    year = context_year(context)
    found: list[date] = []
    for month, day in _days(f"{question}\n{context}"):
        years = [year] if year is not None else _covered_years(feed, month, day) if feed is not None else []
        for candidate in years:
            try:
                found.append(date(candidate, month, day))
            except ValueError:
                continue
    return list(dict.fromkeys(found))[:max(limit, 0)]
