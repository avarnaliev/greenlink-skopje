"""The periods the model writes, read by the program (package D1, 25.11.2026; the owner's addition of 25.11.2026), with
the words of the lexicon and never a model. The program reads no period of the question, so it gives no note on one
(the owner's decision of 26.11.2026, "remove them"; review 6 of D1).

read_period reads one period the model wrote into its first and last day: a bare year, a date written in numbers
day-first or month-first when one part is above 12, and these forms:
  a range of days ("from 1 March 2010 to 5 May 2010", "between March 1, 2010 and May 5, 2010", and with one month
  and year "from 1 to 15 March 2010", "1-15 March 2010", "between March 1 and March 15, 2010") runs from its first
  day to its last
  an exact day ("on 1 February 2008", "February 1, 2008", "2008-02-01") is that day, never its month
  a range of months ("between March and May 2010", "from November 2009 to February 2010", and without a word before
  it "July to September 2026", "June–August 2026"; review 4 of D1) runs from the first day of its first month to
  the last day of its last, and a range of years ("between 2015 and 2019") from 1 January to 31 December; a range
  that runs backwards is no period, and "and" without "between" joins two months, never a range, so it is no
  period either
  a quarter ("Q1 2015", "first quarter of 2015") is its three months
  a month with its year ("in February 2008", with a word of "within" or none) is the whole month, leap years included
  a year after a word of "within" or a year word ("in 2000", "in calendar year 2000") is the whole year; "from 2015"
  with neither "to" nor "onwards" is no period
An impossible day is no period, and its month is not read either; a month without its year is no period. A year
written as a span ("2019/20") is no calendar year and no period, and neither is a year of another kind ("fiscal year
2019"): its word is no word that may stand outside a period, so the text is never one period as a whole.
None when the text has no period or more than one, so it cannot be read surely: a text with one period also holds no
other part a form matched, read or not, and no month, quarter or year outside it ("June and August 2026", "March or
April 2020", "on March 1 and March 15, 2010" and "in 2015 and 2017" are no period; review 8 of D1, 26.11.2026).
None too unless the whole text is that one period (the owner's decision of 26.11.2026, "1, whole text or nothing";
review 9 of D1): outside the period there may be only words of "neutral" ("on", "the") or "within" ("in", "during",
"for") and punctuation. Any other word ("the first half of 2015", "end of 2019", "week 12 of 2020", "Park Zena Borec
in 2019", "from January 2015") leaves the text unread, never read in part.
An open text is never read either (the owner's decision of 27.11.2026; review 11 of D1): its open word is no word that
may stand outside a period, so read_period gives None. is_open tells the program that a text is the model's open text,
to be kept exactly as written, along one path only (review 12 of D1): the text is one open word, a word of "since",
"after", "before" or "until" ("by"), or a word of "range_from" and one of "onwards", around a rest that read_period
itself reads ("before 2015", "since 1 February 2008", "since 13/2/2008", "from January 2015 onwards", "until between
2015 and 2019"). Whether such a word takes its own end in is not sure. A rest read_period cannot read surely ("since
1/7/2007") makes no open text: the text is another text, never read either.
"""

import calendar
import re
from datetime import date
from typing import NamedTuple

from genai_skopje.answering.lexicon import Lexicon, phrase_pattern

# A year of four digits, never one of a span such as 2019/20, 2019-20 or 2019–2020 (a fiscal or school year); a full
# ISO date is read before it.
_YEAR = r"(?<!\d)(?P<{}>\d{{4}})(?!\d)(?!\s*[/–-]\s*\d{{2,4}}(?!\d))"
_ORDINAL = r"(?:st|nd|rd|th)?"
_NUMERIC_RE = re.compile(r"(\d{1,2})([/.\-])(\d{1,2})\2(\d{4})")
_BARE_YEAR_RE = re.compile(r"\d{4}")
_ISO_RE = r"(?<![\w-])(?P<y>\d{4})-(?P<mo>\d{2})-(?P<d>\d{2})(?![\w-])"
# The names of the open words in the lexicon; "range_from" opens a bound only with a word of "onwards" after it.
_OPEN = ("since", "after", "before", "until")


class PeriodReading(NamedTuple):
    """The first and last day of the one period of a text."""
    first: date
    last: date


def _any(phrases: object) -> str:
    return "(?:" + "|".join(phrase_pattern(phrase) for phrase in sorted(phrases, key=len, reverse=True)) + ")"


def _month_end(year: int, month: int) -> date:
    return date(year, month, calendar.monthrange(year, month)[1])


def _patterns(lexicon: Lexicon) -> list[tuple[str, re.Pattern[str]]]:
    periods = lexicon.phrases["periods"]
    # A word before a period: "within" ones and the "joining" ones such as "of".
    link, year_word = _any((*periods["within"], *periods["joining"])), _any(periods["year"])
    since = _any((*periods["range_from"], *lexicon.phrases["comparators"].get("between", ())))
    until, to = _any((*periods["range_to"], *periods["range_and"])), _any(periods["range_to"])
    month = f"(?P<m>{_any(lexicon.months)})\\.?"
    quarter = f"(?P<q>{_any(lexicon.quarters)})"
    first, last = month.replace("<m>", "<m1>"), month.replace("<m>", "<m2>")

    def day(n: str) -> str:
        """A day with its month and year, either way round, its groups named with `n`."""
        return (rf"(?:(?P<da{n}>\d{{1,2}}){_ORDINAL}\s+(?:{link}\s+)?{month.replace('<m>', f'<ma{n}>')},?\s+"
                rf"{_YEAR.format(f'ya{n}')}|{month.replace('<m>', f'<mb{n}>')}\s+(?P<db{n}>\d{{1,2}}){_ORDINAL},?\s+"
                rf"{_YEAR.format(f'yb{n}')})")

    forms = [
        ("days", rf"{since}\s+{day('1')}\s+{until}\s+{day('2')}"),
        # Days that share their month and year (review 1 of D1, 26.11.2026).
        ("days_shared", rf"{since}\s+(?P<d1>\d{{1,2}}){_ORDINAL}\s+{until}\s+(?P<d2>\d{{1,2}}){_ORDINAL}\s+"
                        rf"(?:{link}\s+)?{first},?\s+{_YEAR.format('y')}"),
        ("days_shared", rf"(?<![\w-])(?P<d1>\d{{1,2}}){_ORDINAL}\s*[–-]\s*(?P<d2>\d{{1,2}}){_ORDINAL}\s+"
                        rf"(?:{link}\s+)?{first},?\s+{_YEAR.format('y')}"),
        ("days_shared", rf"{since}\s+{first}\s+(?P<d1>\d{{1,2}}){_ORDINAL}\s+{until}\s+(?:{last}\s+)?"
                        rf"(?P<d2>\d{{1,2}}){_ORDINAL},?\s+{_YEAR.format('y')}"),
        ("day", rf"(?<!\w)(?P<d>\d{{1,2}}){_ORDINAL}\s+(?:{link}\s+)?{month},?\s+{_YEAR.format('y')}"),
        ("day", rf"{month}\s+(?P<d>\d{{1,2}}){_ORDINAL},?\s+{_YEAR.format('y')}"),
        ("iso", _ISO_RE),
        ("months", rf"{since}\s+{first}(?:,?\s+{_YEAR.format('y1')})?\s+{until}\s+{last},?\s+{_YEAR.format('y2')}"),
        # Two months joined by "to" or a dash, without a word before them (review 4 of D1, 26.11.2026).
        ("months", rf"{first}(?:,?\s+{_YEAR.format('y1')})?(?:\s+{to}\s+|\s*[–-]\s*){last},?\s+"
                   rf"{_YEAR.format('y2')}"),
        ("years", rf"{since}\s+(?:{year_word}\s+)?{_YEAR.format('y1')}\s+{until}\s+(?:{year_word}\s+)?"
                  rf"{_YEAR.format('y2')}"),
        ("quarter", rf"(?:{link}\s+)?{quarter}\s+(?:{link}\s+)?{_YEAR.format('y')}"),
        ("month", rf"(?:{link}\s+)?{month},?\s+{_YEAR.format('y')}"),
        ("year", rf"(?:{link}\s+(?:{year_word}\s+)?|{year_word}\s+){_YEAR.format('y')}"),
    ]
    return [(kind, re.compile(form, re.IGNORECASE)) for kind, form in forms]


def _dates(kind: str, match: re.Match[str], lexicon: Lexicon) -> tuple[date, date] | None:
    """The first and last day of a match; None when the dates are impossible or run backwards."""
    months, groups = lexicon.months, match.groupdict()

    def day(n: str) -> date:
        side = "a" if groups[f"da{n}"] else "b"
        return date(int(groups[f"y{side}{n}"]), months[groups[f"m{side}{n}"].lower()], int(groups[f"d{side}{n}"]))

    try:
        if kind == "days":
            start, end = day("1"), day("2")
        elif kind == "days_shared":
            first = months[groups["m1"].lower()]
            last = months[groups["m2"].lower()] if groups.get("m2") else first
            start = date(int(groups["y"]), first, int(groups["d1"]))
            end = date(int(groups["y"]), last, int(groups["d2"]))
        elif kind in ("day", "iso"):
            month = int(groups["mo"]) if kind == "iso" else months[groups["m"].lower()]
            when = date(int(groups["y"]), month, int(groups["d"]))
            return when, when
        elif kind == "months":
            last_year = int(groups["y2"])
            first_year = int(groups["y1"]) if groups["y1"] else last_year
            start = date(first_year, months[groups["m1"].lower()], 1)
            end = _month_end(last_year, months[groups["m2"].lower()])
        elif kind == "years":
            start, end = date(int(groups["y1"]), 1, 1), date(int(groups["y2"]), 12, 31)
        elif kind == "quarter":
            number = lexicon.quarters[" ".join(groups["q"].lower().split())]
            start = date(int(groups["y"]), 3 * number - 2, 1)
            end = _month_end(int(groups["y"]), 3 * number)
        elif kind == "month":
            start = date(int(groups["y"]), months[groups["m"].lower()], 1)
            end = _month_end(start.year, start.month)
        else:
            start, end = date(int(groups["y"]), 1, 1), date(int(groups["y"]), 12, 31)
    except ValueError:
        return None
    return (start, end) if start <= end else None


def _scan(text: str, lexicon: Lexicon) -> tuple[list[tuple[tuple[date, date], re.Match[str]]], int]:
    """The first and last day of each period of `text` with its match, and the number of signs of a period in it: each
    part a form matched, read or not, and each month, quarter or year outside those parts. A part of the text is read
    once, by the first form that matches it."""
    taken: list[tuple[int, int]] = []
    found: list[tuple[tuple[date, date], re.Match[str]]] = []
    for kind, pattern in _patterns(lexicon):
        for match in pattern.finditer(text):
            if any(match.start() < end and start < match.end() for start, end in taken):
                continue
            taken.append(match.span())
            dates = _dates(kind, match, lexicon)
            if dates is not None:
                found.append((dates, match))
    sign = re.compile(rf"{_any((*lexicon.months, *lexicon.quarters))}|{_YEAR.format('y')}", re.IGNORECASE)
    loose = [match for match in sign.finditer(text)
             if not any(match.start() < end and start < match.end() for start, end in taken)]
    return found, len(taken) + len(loose)


def _whole(text: str, lexicon: Lexicon) -> tuple[date, date] | None:
    """The first and last day of the one period of `text`, when every word of it outside that period is a word of
    "neutral" or "within" (the owner's decision of 26.11.2026, "1, whole text or nothing"; review 9 of D1); None
    otherwise."""
    found, signs = _scan(text, lexicon)
    if len(found) != 1 or signs != 1:
        return None
    dates, match = found[0]
    periods = lexicon.phrases["periods"]
    neutral = rf"(?:{_any((*periods['neutral'], *periods['within']))}|\W)*"
    outside = (text[:match.start()], text[match.end():])
    return dates if all(re.fullmatch(neutral, part, re.IGNORECASE) for part in outside) else None


def read_period(text: str, lexicon: Lexicon) -> PeriodReading | None:
    """The first and last day of the one period `text`; None when it cannot be read surely or when the whole text is
    not that one period, an open text (is_open) included."""
    text = text.strip()
    if _BARE_YEAR_RE.fullmatch(text):
        return PeriodReading(date(int(text), 1, 1), date(int(text), 12, 31))
    numeric = _NUMERIC_RE.fullmatch(text)
    if numeric:
        first, second, year = int(numeric[1]), int(numeric[3]), int(numeric[4])
        if (first > 12) == (second > 12):
            return None
        day, month = (first, second) if first > 12 else (second, first)
        try:
            when = date(year, month, day)
        except ValueError:
            return None
        return PeriodReading(when, when)
    whole = _whole(text, lexicon)
    return None if whole is None else PeriodReading(*whole)


def is_open(text: str, lexicon: Lexicon) -> bool:
    """True when `text` is one open word, or a word of "range_from" and one of "onwards", around a rest read_period
    reads ("before 2015", "since 13/2/2008", "from 2015 onwards", "until between 2015 and 2019"): the model's open text,
    which is never read."""
    periods = lexicon.phrases["periods"]
    opening = _any(word for name in _OPEN for word in periods[name])
    text = text.strip()
    found = re.fullmatch(rf"{opening}\s+(?P<rest>.+)", text, re.IGNORECASE | re.DOTALL)
    rest = found["rest"] if found is not None else _onwards_rest(text, lexicon)
    return rest is not None and read_period(rest, lexicon) is not None


def _onwards_rest(text: str, lexicon: Lexicon) -> str | None:
    """The text between a word of "range_from" at the start of `text` and a word of "onwards" at its end, each with a
    space beside it; None when `text` is not so. Each word is found by one anchored match, never by a pattern that
    splits the text between two runs of spaces, so a long run of spaces takes no longer than one (review 13 of D1)."""
    periods = lexicon.phrases["periods"]
    start = re.match(rf"{_any(periods['range_from'])}\s", text, re.IGNORECASE)
    end = re.search(rf"\s{_any(periods['onwards'])}\Z", text, re.IGNORECASE)
    if start is None or end is None:
        return None
    return text[start.end():end.start()]
