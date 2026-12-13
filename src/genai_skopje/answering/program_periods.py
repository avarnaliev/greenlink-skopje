"""The program's periods (the owner's design of 29.11.2026, phase 4 of his seven; exp/p4): the program reads the period
of each part from the question and its Context, and the model only helps where the program cannot.

read_expressions finds every time expression of the question, each with its readings in inclusive dates, by the words
of the lexicon ([periods], [months], [quarters] and [question_periods]) and never a model. A part of the question is
read once, by the first form that matches it:
  a date in numbers, day-first or month-first ("25/12/2016", "12/25/2016") or year-first ("2016/03/03"); one whose
  parts do not show the order is read in the order of the conventions, else both ways
  a fiscal year or a span of two years that follow each other ("FY2019", "FY2019/20", "2019/20"), with the first
  month of the conventions: a span from that month of its first year, a year alone the fiscal year that starts in it
  or the one that ends in it; a calendar year when the fiscal year starts in January; no reading without that month
  a range of years, both ends included ("between 2015 and 2019", "from 2015 through 2019", "2015-2019"); "and" joins
  two years into a range only after a word of "range_start", so "2015 and 2019" are two years
  a half ("the first half of 2018", "H2 2018") and a quarter after its year ("2017 Q4")
  a season the lexicon defines ("winter 2016"); "the last N years" ("the past three years") back from the reference
  year of the conventions, with it or without it; no reading without one
  the forms the model's periods are read with (periods.py), with the words of [question_periods] for a range: ranges
  of days and months, a day, an ISO date, a quarter, a month with its year, a year after a word of "within"
  a year alone ("the 2019 budget")
A year-like number is no year (review of exp/p4, 29.11.2026), alone, after a word of "within" or "joining", or in a
range or span: after a word of "identifiers" ("route 2020", "parcels 2019-2021", "zone 2019-20") or a comparator
("more than 2000"), before a unit ("2500 m2") or a counted noun, a plural word ("a total of 2019 trees", "2000
denars"), in a file name ("permits_2019.csv", "report 2019.pdf"), or outside the plausible years of the settings.
A year, a range of years or a span is sure (explicit) only in a whitelist of forms (strict years, the owner's decisions
of 30.11.2026): a year with an open word ("since 2019"), a year or a range with a time word ("year 2019", "calendar
year 2019", "between the years 2015 and 2019"), or a year or span after a word of "year_lead" ("in 2019?", "during
2019 were ..."); and in every form only a whitelist may follow it: the end, "?", "!", "." or ";" before a space or the
end, a verb of "after_year", a month or quarter, "," or " - " before such a word or a word of "after_clause" ("In
2020, how many"), or a word of "clause_join" right before a word of "after_clause" ("in 2015 and how many"). A
currency sign, a bracket, a unit, a noun, a preposition, a number or ", in MKD" after it ("2000 €", "2000 (MKD)",
"since 2000 cm", "in 2019 in Centar", "In 2019, 5 parks") makes it no sure time. A range without a time word is never
sure, after "between" or "from" alike and with a word of change or without ("between 2015 and 2019", "from 2015 to
2019", "change between 2015 and 2019?", review 4): at most the model picks it. A number alone, "of 2000", "for 2019",
"the 2019 budget" or "a population of 2000 people" is a time too weak to be sure too. A number after a word of
"not_year_before" ("older than 1950", "at 2019 Partizanska Street") is no year, unless an open word ends there
("earlier than 2015").
A time after a word of "unclear_before" ("the end of 2019", "mid-2019", "week 12 of 2020", "winter 2016" when no season
is defined) has no reading, and neither has an impossible date or a range that runs backwards.

read_conventions reads the Context once: the order of a date in numbers (the one order of the source's date columns,
else the one the Context states, as question_values reads it), the first month of a fiscal year (the first month
after a word of "fiscal" in its sentence, or the month after it with a word of "fiscal_end" between: "ending 30 June"
starts in July) and the reference year (the first year after a word of "reference" in its sentence); each None or ""
when the Context says none or more than one.

Two dates joined by a dash or a word of "range_join" ("and" only after a word of "range_start") are one range from the
first to the last, both included ("from 1/3/2019 to 5/3/2019", "between 2019-03-01 and 2019-03-05",
"25/12/2018-5/1/2019"); dates in numbers are read in one order together. Times joined by a comma or a word of
"list_join" ("in 2015 and 2019", "in Q4 2019 or Q1 2020"), and a time after a month, quarter or half without a year
so joined ("in March and May 2019"), are marked as listed: a part of a list is never a sure period.

A time that is no range opens with the open word right before it, "the" allowed between ("since 2015", "before the
second quarter of 2015"), or right after it ("2015 or later"), and the expression takes the word in. Its first and last
day give the open end: "start_inclusive" from its first day, "start_exclusive" from the day after its last,
"end_inclusive" up to its last day, "end_exclusive" up to the day before its first; "end_unclear" gives both readings
of the end ("until 2015": up to 31 December 2015 or up to 31 December 2014), and "start_or_within" alone both from its
first day and the time itself ("from 2015"). A word of "after_start" or "after_end" after it opens it from its first
day or up to its last, alone or after a word of "start_or_within" ("from 2015 onwards"); after any other open word the
expression has no reading.

assign_expressions gives each part of the reading the expressions of its own piece of the question, as package B2
splits a question into parts, with those of a first piece without a question word ("In 2019, how many ..."); when the
pieces do not match the parts, every part gets every expression, and so does a part whose piece does not hold its words
(measure and entity) or holds another part's (overlapping words, or the model ordered the parts otherwise than the
question): such a part is "shared", never sure (reviews 1 and 2 of exp/p4).

decide_periods decides each part, against the model's period as D4 reads it (its conditions of time together, or the
old and new of a change; "unread" when one cannot be read): one sure reading replaces a model period that is absent or
unread ("program"), the same reading changes nothing ("agree"), several readings or one the model's period contradicts
go to a pick with the model's own as an option ("pick"); a part keeps the model's period ("kept") when an expression
of its piece cannot be read, when its piece has none while the question has some, or when the model's period cannot be
read and the question has none; without any time words a model period goes to a pick against "no time condition".
A part computed from others is never changed. A change or a comparison gets old and new from its two expressions in
order of the calendar with a word of "change_verbs", or from the ends of its one range after a word of "range_start"
or with such a word; otherwise both orders are candidates, never sure (review of exp/p4). Such a word counts only in
the part's own text (the shared first piece and its piece) and only as a verb: never after a word of "noun_before"
("the change"), and only before the end, punctuation other than a hyphen, a number, a word of "after_change", or a
word of "change_number" before a number ("change between", "increase in 2019"; never "rose bushes", "rose and tulip
beds", "the increase in benches"). The word only orders; it never makes a time sure: the old and new are sure only
when every expression is (a range only with a time word, review 4 of the strict years, 30.11.2026).
settle_periods asks the model to pick, every part in one call (letters shuffled by the question's ID, "none" allowed),
and apply_periods writes the result where the model writes a period; trace_periods gives the phase for the trace of a
dev run.
"""

import hashlib
import re
import string
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import date, timedelta

from genai_skopje.answering.lexicon import EQUALS, Lexicon, PeriodWords
from genai_skopje.answering.loop import LENGTH, NO_ROOM, question_text
from genai_skopje.answering.output import OutputError, read_json
from genai_skopje.answering.periods import _any, _dates, _month_end, _patterns, is_open, read_period
from genai_skopje.answering.prompts import EMPTY, Prompts
from genai_skopje.answering.question_values import _DATE_RE, _DMY_RE, _MDY_RE, _one, _part_re
from genai_skopje.answering.understanding import INCLUDE, Filter, Part, Period, Understanding
from genai_skopje.budget import BudgetExceeded, QuestionBudget, RunLog
from genai_skopje.dataset import Question
from genai_skopje.model.call import ContextOverflow, budgeted_chat
from genai_skopje.model.server import ModelServer, ServerProtocolError, ServerRequestError
from genai_skopje.packing import PackingSettings, estimate_tokens

# A year of four digits; a year alone is one of 1800 to 2099.
_Y = r"(?<!\d)(?P<{}>\d{{4}})(?!\d)"
_BARE_YEAR = re.compile(r"(?<![\w.,/:])(?<!\d[–-])(?P<y>(?:1[89]|20)\d{2})(?![\w]|[.,/:–-]\d|\.\w)")
_YMD = re.compile(r"(?<![\w./\-])(?P<y>\d{4})([/.])(?P<mo>\d{1,2})\2(?P<d>\d{1,2})(?![\w]|[./\-]\d)")
# Two years written as one span ("2019/20", "2019/2020", "2019-20"): a fiscal or school year.
# Two dates in numbers joined by a dash, each day-first or month-first ("25/12/2018-5/1/2019").
_NUMERIC_RANGE = re.compile(r"(?<![\w./\-])(\d{1,2})([/.])(\d{1,2})\2(\d{4})\s*[–-]\s*"
                            r"(\d{1,2})([/.])(\d{1,2})\6(\d{4})(?![\w]|[./\-]\d)")
# The kinds of one day, which two of may make a range.
_DAY_KINDS = ("numeric", "ymd", "iso", "day")
_SPAN = re.compile(r"(?<![\d/–-])(?P<y1>\d{4})\s*(?:/\s*(?P<y2>\d{2}|\d{4})|[–-]\s*(?P<y3>\d{2}))(?![\d/–-])")
_ONE_DAY = timedelta(days=1)
# The open words right before a time, and right after it.
_BEFORE = ("start_inclusive", "start_exclusive", "end_inclusive", "end_exclusive", "end_unclear", "start_or_within")
_AFTER = ("after_start", "after_end")
# The kinds of a range, never opened.
_RANGES = ("years", "months", "days", "days_shared")
# The kinds whose match may be a bare number, and the endings of a word in -s that is no plural.
_NUMBER_KINDS = ("year", "years", "span")
_SINGULAR_S = ("ss", "us", "is")
# A year or an ISO date the model wrote as a value; the ops whose period is their old and new.
_YEAR_VALUE = re.compile(r"[12]\d{3}")
_ISO_DAY = re.compile(r"\d{4}-\d{2}-\d{2}")
_CHANGE_OPS = ("CHANGE", "COMPARE")
# Whose a choice is besides the program's, and the reasons of a kept part that are marked period_ambiguous.
MODEL = "model"
_DOUBT = ("unread_expression", "no_pick", "several_time_columns", "weak_evidence", "list", "change_order")
# The pick: its stage in the run log, the letters of the options, the answer for none of them, and what ends it.
STAGE = "periods"
_LETTERS = string.ascii_uppercase
_NO_PICK = "none"
_STOPS = ((BudgetExceeded, "budget_exhausted"), (ContextOverflow, "context_overflow"),
          (ServerRequestError, "request_error"))


@dataclass(frozen=True)
class Span:
    """A reading of a time expression: its first and last day, both included; None for an open end."""
    first: date | None
    last: date | None


@dataclass(frozen=True)
class Expression:
    """A time expression of the question: its words and place, its kind, and its readings (none when the program
    cannot read it surely). `value` is the expression as one condition value ("2015", "2015-03-01") and `ends` the two
    ends of a range as values ("2015", "2019"), for the old and new of a change; None when there are none."""
    text: str
    start: int
    end: int
    kind: str
    readings: tuple[Span, ...]
    value: str | None = None
    ends: tuple[str, str] | None = None
    # The role of the open word around it ("start_inclusive", "end_unclear", ...); "" for a closed period.
    bound: str = ""
    explicit: bool = True
    # A time of a list ("in 2015 and 2019"): never a sure period alone.
    listed: bool = False


@dataclass(frozen=True)
class Conventions:
    """What the Context and the sources say about time: the order of a date in numbers ("dmy", "mdy" or ""), the
    first month of a fiscal year and the reference year of "the last N years" (None when not said once)."""
    date_order: str = ""
    fiscal_start: int | None = None
    reference_year: int | None = None


# The reader of a form: the readings, value and ends of a match (no readings when it cannot be read surely).
_Reader = Callable[[re.Match[str]], tuple[tuple[Span, ...], str | None, tuple[str, str] | None]]


def _starts(phrases: object) -> str:
    """Any of `phrases` as whole words at their start only, so "FY" matches in "FY2019"."""
    return "(?:" + "|".join(r"(?<!\w)" + r"\s+".join(map(re.escape, phrase.split()))
                            for phrase in sorted(phrases, key=len, reverse=True)) + ")"


def _closed(first: date, last: date) -> tuple[Span, ...]:
    return (Span(first, last),) if first <= last else ()


def _year(year: int) -> Span:
    return Span(date(year, 1, 1), date(year, 12, 31))


def _day(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _orders(dates: tuple[tuple[int, int, int], ...], conventions: Conventions) -> tuple[str, ...]:
    """The orders ("dmy", "mdy") dates in numbers are read in together: the one a part above 12 shows, else the one of
    the conventions, else both."""
    shown = {"dmy" if first > 12 else "mdy" for first, second, _ in dates if first > 12 or second > 12}
    if len(shown) == 1:
        return (shown.pop(),)
    if shown:
        return ()
    return (conventions.date_order,) if conventions.date_order else ("dmy", "mdy")


def _numeric_day(parts: tuple[int, int, int], order: str) -> date | None:
    first, second, year = parts
    return _day(year, second, first) if order == "dmy" else _day(year, first, second)


def _fiscal(year: int, start: int) -> Span:
    """The fiscal year that starts in month `start` of `year`."""
    return Span(date(year, start, 1), date(year + 1, start, 1) - _ONE_DAY)


def _range_lexicon(lexicon: Lexicon, words: PeriodWords) -> Lexicon:
    """`lexicon` with the range words of [question_periods] in [periods], for the forms of periods.py."""
    periods = dict(lexicon.phrases["periods"])
    periods["range_from"] = words.lists["range_start"]
    periods["range_to"] = tuple(word for word in words.lists["range_join"] if word not in periods["range_and"])
    return replace(lexicon, phrases={**lexicon.phrases, "periods": periods})


def _forms(lexicon: Lexicon, words: PeriodWords, conventions: Conventions) -> list[tuple[str, re.Pattern[str],
                                                                                            _Reader]]:
    """Every form of a time expression in the order it is read, each with its reader."""
    lists = words.lists
    periods = lexicon.phrases["periods"]
    year_word, joining = _any(periods["year"]), _any(periods["joining"])
    # A time word before a year of a range, "the" allowed before it ("between the years 2015 and 2019").
    named = rf"(?:(?:{_any(periods['neutral'])}\s+)?{_any((*periods['year'], *lists['year_units']))}\s+)?"
    joins = [word for word in lists["range_join"] if word not in periods["range_and"]]
    ranged = _range_lexicon(lexicon, words)

    def numeric(match: re.Match[str]) -> tuple[tuple[Span, ...], str | None, None]:
        parts = (int(match[1]), int(match[3]), int(match[4]))
        days = [_numeric_day(parts, order) for order in _orders((parts,), conventions)]
        if None in days:
            return (), None, None
        found = tuple(dict.fromkeys(Span(when, when) for when in days))
        return found, found[0].first.isoformat() if len(found) == 1 else None, None

    def numeric_range(match: re.Match[str]) -> tuple[tuple[Span, ...], None, tuple[str, str] | None]:
        ends = ((int(match[1]), int(match[3]), int(match[4])), (int(match[5]), int(match[7]), int(match[8])))
        spans = []
        for order in _orders(ends, conventions):
            first, last = _numeric_day(ends[0], order), _numeric_day(ends[1], order)
            if first is not None and last is not None and first <= last:
                spans.append(Span(first, last))
        found = tuple(dict.fromkeys(spans))
        if len(found) != 1 or found[0].first is None or found[0].last is None:
            return found, None, None
        return found, None, (found[0].first.isoformat(), found[0].last.isoformat())

    def fiscal(match: re.Match[str]) -> tuple[tuple[Span, ...], str | None, None]:
        start, first = conventions.fiscal_start, int(match["y1"])
        second = match.groupdict().get("y2") or match.groupdict().get("y3")
        if start is None:
            return (), None, None
        if second is not None:
            following = int(second) if len(second) == 4 else first - first % 100 + int(second)
            following += 100 if following < first else 0
            if following != first + 1 or start == 1:
                return (), None, None
            return (_fiscal(first, start),), None, None
        if start == 1:
            return (_year(first),), str(first), None
        return (_fiscal(first, start), _fiscal(first - 1, start)), None, None

    def last_years(match: re.Match[str]) -> tuple[tuple[Span, ...], None, None]:
        reference, count = conventions.reference_year, match["n"]
        number = int(count) if count.isdigit() else words.numbers[count.lower()]
        if reference is None or number < 1:
            return (), None, None
        return (Span(date(reference - number + 1, 1, 1), date(reference, 12, 31)),
                Span(date(reference - number, 1, 1), date(reference - 1, 12, 31))), None, None

    def ymd(match: re.Match[str]) -> tuple[tuple[Span, ...], str | None, None]:
        when = _day(int(match["y"]), int(match["mo"]), int(match["d"]))
        return ((Span(when, when),), when.isoformat(), None) if when is not None else ((), None, None)

    def unread(_match: re.Match[str]) -> tuple[tuple[Span, ...], None, None]:
        return (), None, None

    def years(match: re.Match[str]) -> tuple[tuple[Span, ...], None, tuple[str, str] | None]:
        first, last = int(match["y1"]), int(match["y2"])
        found = _closed(date(first, 1, 1), date(last, 12, 31))
        return found, None, (match["y1"], match["y2"]) if found else None

    def half(match: re.Match[str]) -> tuple[tuple[Span, ...], None, None]:
        number, year = words.halves[" ".join(match["h"].lower().split())], int(match["y"])
        return (Span(date(year, 6 * number - 5, 1), _month_end(year, 6 * number)),), None, None

    def quarter(match: re.Match[str]) -> tuple[tuple[Span, ...], None, None]:
        number, year = lexicon.quarters[" ".join(match["q"].lower().split())], int(match["y"])
        return (Span(date(year, 3 * number - 2, 1), _month_end(year, 3 * number)),), None, None

    def season(match: re.Match[str]) -> tuple[tuple[Span, ...], None, None]:
        first, last = words.seasons[" ".join(match["s"].lower().split())]
        year = int(match["y"])
        if first <= last:
            return (Span(date(year, first, 1), _month_end(year, last)),), None, None
        return (Span(date(year - 1, first, 1), _month_end(year, last)),
                Span(date(year, first, 1), _month_end(year + 1, last))), None, None

    def bare(match: re.Match[str]) -> tuple[tuple[Span, ...], str, None]:
        return (_year(int(match["y"])),), match["y"], None

    def reused(kind: str) -> _Reader:
        def read(match: re.Match[str]) -> tuple[tuple[Span, ...], str | None, tuple[str, str] | None]:
            dates = _dates(kind, match, ranged)
            if dates is None:
                return (), None, None
            value = (dates[0].isoformat() if kind in ("day", "iso") else match["y"] if kind == "year" else None)
            ends = ((match["y1"], match["y2"]) if kind == "years"
                    else (dates[0].isoformat(), dates[1].isoformat()) if kind in ("days", "days_shared") else None)
            return (Span(*dates),), value, ends
        return read

    halves = _any(words.halves)
    forms: list[tuple[str, re.Pattern[str], _Reader]] = [
        ("days", _NUMERIC_RANGE, numeric_range),
        ("numeric", _DATE_RE, numeric),
        ("ymd", _YMD, ymd),
        ("fiscal", re.compile(rf"{_starts(lists['fiscal'])}\s*(?P<y1>\d{{4}})(?:\s*[/–-]\s*(?P<y2>\d{{4}}|\d{{2}}))?"
                              r"(?!\d)", re.IGNORECASE), fiscal),
        ("span", _SPAN, fiscal),
        ("years", re.compile(rf"{_any(lists['range_start'])}\s+{named}{_Y.format('y1')}"
                             rf"(?:\s*[–-]\s*|\s+{_any(lists['range_join'])}\s+){named}{_Y.format('y2')}",
                             re.IGNORECASE), years),
        ("years", re.compile(rf"(?:{year_word}\s+)?{_Y.format('y1')}(?:\s*[–-]\s*|\s+{_any(joins)}\s+)"
                             rf"(?:{year_word}\s+)?{_Y.format('y2')}", re.IGNORECASE), years),
        ("half", re.compile(rf"(?P<h>{halves})\s+(?:{joining}\s+)?(?:{year_word}\s+)?{_Y.format('y')}",
                            re.IGNORECASE), half),
        ("half", re.compile(rf"{_Y.format('y')}\s+(?P<h>{halves})", re.IGNORECASE), half),
        ("quarter", re.compile(rf"{_Y.format('y')}\s+(?P<q>{_any(lexicon.quarters)})", re.IGNORECASE), quarter),
    ]
    if words.seasons:
        forms.append(("season", re.compile(rf"(?P<s>{_any(words.seasons)})\s+(?:{joining}\s+)?{_Y.format('y')}",
                                           re.IGNORECASE), season))
    forms.append(("last_years", re.compile(rf"{_any(lists['last_years'])}\s+(?P<n>\d{{1,2}}|{_any(words.numbers)})"
                                           rf"\s+{_any(lists['year_units'])}", re.IGNORECASE), last_years))
    forms += [(kind, pattern, reused(kind)) for kind, pattern in _patterns(ranged)]
    forms.append(("year", _BARE_YEAR, bare))
    return forms


def _no_time(question: str, kind: str, match: re.Match[str], lexicon: Lexicon, words: PeriodWords,
             years: tuple[int, int] | None) -> bool:
    """True when a match is a number, no time: a year outside `years`, or a year-like number of a year, a range or a
    span after a word of "identifiers" or a comparator, or before a unit or a counted noun (a plural word)."""
    if years is not None and any(not years[0] <= int(number) <= years[1]
                                 for number in re.findall(r"(?<!\d)\d{4}(?!\d)", match[0])):
        return True
    if kind not in _NUMBER_KINDS:
        return False
    digit = match.start() + re.search(r"\d", match[0]).start()
    before, after = question[:digit], question[match.end():]
    # After "than", "at", "on" or a comparative a number is no year, unless an open word ends there ("earlier than").
    opening = re.search(rf"{_any(word for role in _BEFORE for word in words.lists[role])}\s+$", before, re.IGNORECASE)
    if opening is None and re.search(rf"{_any(words.lists['not_year_before'])}\s+$", before, re.IGNORECASE):
        return True
    comparators = _any(phrase for name, phrases in lexicon.phrases["comparators"].items() if name != "between"
                       for phrase in phrases)
    noun = re.match(r"\s+(?P<w>[^\W\d_]+)", after)
    # A word that may follow a time ("onwards", "or later") is no counted noun.
    follow = {phrase.split()[0] for role in (*_AFTER, "range_join") for phrase in words.lists[role]}
    said = noun["w"].lower() if noun is not None else ""
    counted = said.endswith("s") and not said.endswith(_SINGULAR_S) and said not in follow
    return (counted or re.search(rf"(?:{comparators}|{_any(words.lists['identifiers'])})\s*$", before,
                                 re.IGNORECASE) is not None
            or re.match(rf"\s*(?:{_any(lexicon.units)}|%)", after, re.IGNORECASE) is not None)


def _explicit(question: str, item: Expression, lexicon: Lexicon, words: PeriodWords) -> bool:
    """True when a year, a range of years or a span is in the whitelist of sure forms (strict years, the owner's
    decisions of 30.11.2026), and only an allowed word follows it (_next_allowed): a year with an open word ("since
    2019"), a year or a range after a word of [periods] year or of "year_units" ("between the years 2015 and 2019"), or
    a year or span after a word of "year_lead". A range without a time word ("between 2015 and 2019", "from 2015 to
    2019", "2015-2019") is never sure, with a word of change or without (review 4); nor are "of 2000" or "for 2019".
    Any other kind of expression names its time itself."""
    if item.kind not in _NUMBER_KINDS:
        return True
    if not _next_allowed(question[item.end:], lexicon, words):
        return False
    if item.bound or _time_worded(question, item, lexicon, words):
        return True
    if item.kind in _RANGES:
        return False
    before = question[:item.start]
    lead = _any(words.lists["year_lead"])
    return (re.match(rf"{lead}\s", item.text, re.IGNORECASE) is not None
            or re.search(rf"{lead}\s+$", before, re.IGNORECASE) is not None)


def _time_worded(question: str, item: Expression, lexicon: Lexicon, words: PeriodWords) -> bool:
    """True when a word of [periods] year or of "year_units" is in `item` or right before it ("year 2019", "between the
    years 2015 and 2019")."""
    time_word = _any((*lexicon.phrases["periods"]["year"], *words.lists["year_units"]))
    return (re.search(time_word, item.text, re.IGNORECASE) is not None
            or re.search(rf"{time_word}\s+$", question[:item.start], re.IGNORECASE) is not None)


def _next_allowed(after: str, lexicon: Lexicon, words: PeriodWords) -> bool:
    """True when only the whitelist follows a sure year or range (review 2 of the strict years, 30.11.2026): the end;
    "?", "!", "." or ";" before a space or the end; a verb of "after_year", a month or a quarter; "," or " - " before
    such a word or a word of "after_clause" ("In 2020, how many ..."); or a word of "clause_join", after a comma or not,
    right before a word of "after_clause" ("in 2015 and how many ...", review 3). A currency sign, a bracket, a unit, a
    noun, a preposition, a number ("2019.5", "In 2019, 5 parks"), ", in MKD" or "and tulips" never."""
    if re.fullmatch(r"\s*(?:[?!.;](?:\s.*)?)?", after, re.DOTALL):
        return True
    allowed = {*words.lists["after_year"], *lexicon.months, *lexicon.quarters}
    token = re.match(r"\s+(?P<w>[^\W\d_]+)(?!\w)", after)
    if token is not None and token["w"].lower() in allowed:
        return True
    clause = set(words.lists["after_clause"])
    joined = re.match(r"(?:\s*,|\s+-)\s+(?P<w>[^\W\d_]+)(?!\w)", after)
    if joined is not None and joined["w"].lower() in {*allowed, *clause}:
        return True
    linked = re.match(rf"(?:\s*,)?\s+{_any(words.lists['clause_join'])}\s+(?P<w>[^\W\d_]+)(?!\w)", after, re.IGNORECASE)
    return linked is not None and linked["w"].lower() in clause


def _unclear(question: str, start: int, lexicon: Lexicon, words: PeriodWords) -> int | None:
    """Where a word of "unclear_before" starts that stands right before the time at `start`, with a number, a word of
    "joining" or "the" between them ("the end of 2019", "mid-2019", "week 12 of 2020"); None when there is none."""
    periods = lexicon.phrases["periods"]
    link = _any((*periods["joining"], *periods["within"], *periods["neutral"]))
    found = re.search(rf"{_any(words.lists['unclear_before'])}(?:[\s-]+\d{{1,2}})?[\s-]+(?:{link}\s+)*$",
                      question[:start], re.IGNORECASE)
    return None if found is None else found.start()


def _role(found: re.Match[str] | None, words: PeriodWords, roles: tuple[str, ...]) -> str:
    """The role of the open word `found` matched; "" for none."""
    if found is None:
        return ""
    said = " ".join(found["w"].lower().split())
    return next(role for role in roles if said in words.lists[role])


def _open_readings(before: str, after: str, span: Span) -> tuple[Span, ...]:
    """The readings of the closed `span` opened by the word `before` it and the word `after` it."""
    first, last = span.first, span.last
    assert first is not None and last is not None
    if after:
        if before not in ("", "start_or_within"):
            return ()
        return (Span(first, None),) if after == "after_start" else (Span(None, last),)
    return {"start_inclusive": (Span(first, None),), "start_exclusive": (Span(last + _ONE_DAY, None),),
            "end_inclusive": (Span(None, last),), "end_exclusive": (Span(None, first - _ONE_DAY),),
            "end_unclear": (Span(None, last), Span(None, first - _ONE_DAY)),
            "start_or_within": (Span(first, None), span)}[before]


def _opened(question: str, item: Expression, lexicon: Lexicon, words: PeriodWords) -> Expression:
    """`item` with the open word right before or after it taken in, and its readings opened; as it is when it is a
    range or has no open word."""
    if item.kind in _RANGES:
        return item
    neutral = _any(lexicon.phrases["periods"]["neutral"])
    before = re.search(rf"(?P<w>{_any(word for role in _BEFORE for word in words.lists[role])})\s+(?:{neutral}\s+)?$",
                       question[:item.start], re.IGNORECASE)
    after = re.match(rf"\s+(?P<w>{_any(word for role in _AFTER for word in words.lists[role])})",
                     question[item.end:], re.IGNORECASE)
    if before is None and after is None:
        return item
    start = before.start() if before is not None else item.start
    end = item.end + after.end() if after is not None else item.end
    roles = (_role(before, words, _BEFORE), _role(after, words, _AFTER))
    readings = _open_readings(*roles, item.readings[0]) if len(item.readings) == 1 else ()
    return replace(item, text=question[start:end], start=start, end=end, readings=readings, value=None, ends=None,
                   bound=roles[1] or roles[0])


def _fiscal_start(context: str, lexicon: Lexicon, words: PeriodWords) -> int | None:
    """The first month of a fiscal year the Context names once; None otherwise."""
    starts: set[int] = set()
    months = _any(lexicon.months)
    for found in re.finditer(rf"{_starts(words.lists['fiscal'])}(?!\w)(?P<rest>[^.;\n]{{0,60}})", context,
                             re.IGNORECASE):
        month = re.search(months, found["rest"], re.IGNORECASE)
        if month is None:
            continue
        number = lexicon.months[month[0].lower()]
        ending = re.search(_any(words.lists["fiscal_end"]), found["rest"][:month.start()], re.IGNORECASE)
        starts.add(number % 12 + 1 if ending is not None else number)
    return starts.pop() if len(starts) == 1 else None


def _reference_year(context: str, words: PeriodWords) -> int | None:
    """The one year the Context names after a word of "reference" in its sentence; None otherwise."""
    years = {int(found["y"]) for found in re.finditer(
        rf"{_any(words.lists['reference'])}[^.;\n]{{0,30}}?(?<!\d)(?P<y>(?:19|20)\d{{2}})(?!\d)", context,
        re.IGNORECASE)}
    return years.pop() if len(years) == 1 else None


def read_conventions(context: str, lexicon: Lexicon, date_orders: frozenset[str] = frozenset()) -> Conventions:
    """The conventions of `context`, with the orders ("dmy", "mdy") of the source's date columns."""
    source = _one("dmy", "dmy" in date_orders, "mdy", "mdy" in date_orders)
    stated = _one("dmy", _DMY_RE.search(context) is not None, "mdy", _MDY_RE.search(context) is not None)
    words = lexicon.question_periods
    if words is None:
        return Conventions(source or stated)
    return Conventions(source or stated, _fiscal_start(context, lexicon, words), _reference_year(context, words))


def read_expressions(question: str, lexicon: Lexicon, conventions: Conventions = Conventions(), *,
                     years: tuple[int, int] | None = None) -> tuple[Expression, ...]:
    """Every time expression of `question` in order, within the plausible `years` (first and last; None: any); none
    when the lexicon has no [question_periods]."""
    words = lexicon.question_periods
    if words is None:
        return ()
    taken: list[tuple[int, int]] = []
    found: list[Expression] = []
    for kind, pattern, read in _forms(lexicon, words, conventions):
        for match in pattern.finditer(question):
            if any(match.start() < end and start < match.end() for start, end in taken):
                continue
            if _no_time(question, kind, match, lexicon, words, years):
                continue
            taken.append(match.span())
            readings, value, ends = read(match)
            start = _unclear(question, match.start(), lexicon, words)
            if start is not None:
                readings, value, ends = (), None, None
            start = match.start() if start is None else start
            found.append(Expression(question[start:match.end()], start, match.end(), kind, readings,
                                    value if readings else None, ends if readings else None))
    # Two days joined as a range first, so that "from" before them is the range's word, never an open word.
    opened = [_opened(question, item, lexicon, words)
              for item in _joined(question, sorted(found, key=lambda item: item.start), lexicon, words, conventions)]
    return _listed(question, [replace(item, explicit=_explicit(question, item, lexicon, words)) for item in opened],
                   lexicon, words)


def _joined(question: str, found: list[Expression], lexicon: Lexicon, words: PeriodWords,
            conventions: Conventions) -> list[Expression]:
    """`found` with every two days joined as a range ("from 1/3/2019 to 5/3/2019") made one range expression."""
    joined: list[Expression] = []
    index = 0
    while index < len(found):
        first = found[index]
        second = found[index + 1] if index + 1 < len(found) else None
        merged = _range_of(question, first, second, lexicon, words, conventions) if second is not None else None
        joined.append(merged or first)
        index += 2 if merged is not None else 1
    return joined


def _range_of(question: str, first: Expression, second: Expression, lexicon: Lexicon, words: PeriodWords,
              conventions: Conventions) -> Expression | None:
    """The range from day `first` to day `second` when a dash or a word of "range_join" joins them; None otherwise."""
    if first.kind not in _DAY_KINDS or second.kind not in _DAY_KINDS or first.bound or second.bound:
        return None
    opening = re.search(rf"{_any(words.lists['range_start'])}\s+$", question[:first.start], re.IGNORECASE)
    joins = [word for word in words.lists["range_join"]
             if opening is not None or word not in lexicon.phrases["periods"]["range_and"]]
    if not re.fullmatch(rf"\s*(?:[–-]|{_any(joins)})\s*", question[first.end:second.start], re.IGNORECASE):
        return None
    pairs: list[tuple[Span, Span]]
    numbers = [_DATE_RE.fullmatch(item.text) for item in (first, second)]
    if all(numbers):
        dates = tuple((int(found[1]), int(found[3]), int(found[4])) for found in numbers if found is not None)
        pairs = [(Span(one, one), Span(two, two)) for order in _orders(dates, conventions)
                 if (one := _numeric_day(dates[0], order)) is not None
                 and (two := _numeric_day(dates[1], order)) is not None]
    else:
        pairs = [(one, two) for one in first.readings for two in second.readings]
    spans = tuple(dict.fromkeys(Span(one.first, two.last) for one, two in pairs
                                if one.first is not None and two.last is not None and one.first <= two.last))
    start = opening.start() if opening is not None else first.start
    ends = (first.value, second.value) if first.value and second.value and len(spans) == 1 else None
    return Expression(question[start:second.end], start, second.end, "days", spans, None, ends)


def _listed(question: str, found: list[Expression], lexicon: Lexicon, words: PeriodWords) -> tuple[Expression, ...]:
    """`found` with the times of a list marked: two times joined by a comma or a word of "list_join", and a time after
    a month, quarter or half without a year so joined ("in March and May 2019")."""
    join = rf"\s*(?:,\s*(?:{_any(words.lists['list_join'])}\s+)?|{_any(words.lists['list_join'])}\s+)"
    listed = [False] * len(found)
    for index in range(len(found) - 1):
        if re.fullmatch(join + r"\s*", question[found[index].end:found[index + 1].start], re.IGNORECASE):
            listed[index] = listed[index + 1] = True
    unit = rf"(?:{_any((*lexicon.months, *lexicon.quarters, *words.halves))})\.?"
    periods = lexicon.phrases["periods"]
    link = _any((*periods["within"], *periods["joining"], *periods["neutral"]))
    for index, item in enumerate(found):
        if re.search(rf"{unit}{join}(?:{link}\s+)*$", question[:item.start], re.IGNORECASE):
            listed[index] = True
    return tuple(replace(item, listed=True) if mark else item for item, mark in zip(found, listed))


@dataclass(frozen=True)
class PartTimes:
    """The time expressions a part of the reading (from 1) is given; `shared` when the pieces of the question did not
    match the parts, so every part was given every expression."""
    part: int
    expressions: tuple[Expression, ...]
    shared: bool = False


def _pieces(question: str, part_words: tuple[str, ...]) -> tuple[tuple[int, int] | None, list[tuple[int, int]]]:
    """The shared first piece of `question` (None when there is none) and the pieces of its parts, as package B2 splits
    a question at a question word of `part_words` (question_values): a first piece without any question word is no part
    when more follow; the whole question is one piece without part words."""
    found = _part_re(part_words)
    if found is None:
        return None, [(0, len(question))]
    any_word, split = found
    cuts = [0, *(at for match in split.finditer(question) for at in match.span()), len(question)]
    pieces = [(cuts[at], cuts[at + 1]) for at in range(0, len(cuts), 2) if question[cuts[at]:cuts[at + 1]].strip()]
    if len(pieces) > 1 and any_word.search(question[slice(*pieces[0])]) is None:
        return pieces[0], pieces[1:]
    return None, pieces or [(0, len(question))]


def assign_expressions(reading: Understanding, question: str, expressions: tuple[Expression, ...],
                       part_words: tuple[str, ...]) -> tuple[PartTimes, ...]:
    """The expressions of each part of `reading`: those of its own piece of `question` and of a shared first piece when
    the pieces match the parts one to one, else every expression for every part."""
    head, pieces = _pieces(question, part_words)
    count = len(reading.parts)
    if len(pieces) != count and count > 1:
        return tuple(PartTimes(part, expressions, True) for part in range(1, count + 1))
    if count == 1:
        return (PartTimes(1, expressions),)

    def within(span: tuple[int, int] | None, item: Expression) -> bool:
        return span is not None and span[0] <= item.start and item.end <= span[1]

    texts = [question[slice(*piece)] for piece in pieces]
    named = [[_names(part, text) for text in texts] for part in reading.parts]
    # A part owns its piece only when the piece holds its words and no other part's (review 2 of exp/p4): overlapping
    # words, or a part the model ordered otherwise, give every expression and never a sure one.
    shared = {index for index in range(count)
              if not named[index][index] or any(named[other][index] for other in range(count) if other != index)}
    return tuple(PartTimes(part, expressions, True) if part - 1 in shared
                 else PartTimes(part, tuple(item for item in expressions if within(head, item) or within(piece, item)))
                 for part, piece in enumerate(pieces, start=1))


def _names(part: Part, text: str) -> bool:
    """True when `text` holds a word of the part's measure or entity, by its first letters ("bench" in "benches")."""
    words = re.findall(r"[^\W\d_]{3,}", f"{part.measure} {part.entity}".lower())
    stems = {word[:max(4, len(word) - 2)] for word in words}
    return any(re.search(rf"(?<!\w){re.escape(stem)}", text, re.IGNORECASE) for stem in stems)


# The decisions of a part: the program's sure reading, the same as the model's, one to pick by the model, the model's
# kept, no time condition on either side, and a part computed from others, never changed.
PROGRAM, AGREE, PICK, KEPT, NONE, DEPENDENT = "program", "agree", "pick", "kept", "none", "dependent"


@dataclass(frozen=True)
class Choice:
    """An option for a part: a period (None: no time condition), or the old and new of a change; `by` names whose it
    is, "program" or "model"."""
    span: Span | None = None
    old: str = ""
    new: str = ""
    by: str = PROGRAM


@dataclass(frozen=True)
class PartDecision:
    """What the program decided for a part (from 1): the expressions it was given, its candidates, the model's reading
    (None when the model's period cannot be read), the decision with its reason, the options of a pick and the choice
    that holds (None: the reading stays)."""
    part: int
    op: str
    expressions: tuple[Expression, ...]
    shared: bool
    candidates: tuple[Choice, ...]
    model: Choice | None
    decision: str
    reason: str = ""
    options: tuple[Choice, ...] = ()
    chosen: Choice | None = None
    pick: str = ""


def _iso_day(text: str) -> date | None:
    if not _ISO_DAY.fullmatch(text):
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def _identifier(text: str, lexicon: Lexicon) -> bool:
    """True when `text` holds a word of "identifiers" ("route", "code", "permit_id" read as "permit id"): it names a
    thing by a number."""
    words = lexicon.question_periods
    return words is not None and re.search(_any(words.lists["identifiers"]), text.replace("_", " "),
                                           re.IGNORECASE) is not None


def _time_like(condition: Filter, lexicon: Lexicon) -> bool:
    """True for a condition of time as D4 reads one, included or excluded: a period, a year, an ISO date or an open
    text; a year-like value of a column named by a word of "identifiers" ("route = 2020") is no time."""
    value = condition.value.strip()
    if _YEAR_VALUE.fullmatch(value) is not None:
        return condition.period is not None or not _identifier(condition.column, lexicon)
    return condition.period is not None or _iso_day(value) is not None or is_open(value, lexicon)


def _is_time(condition: Filter, lexicon: Lexicon) -> bool:
    """True for an included condition of time, the one a part's period is."""
    return condition.polarity == INCLUDE and _time_like(condition, lexicon)


def _filter_span(condition: Filter, lexicon: Lexicon) -> Span | None:
    """The period of a condition of time, as D4 reads it; None when it cannot be read."""
    if condition.period is not None:
        if condition.comparator not in (EQUALS, "between"):
            return None
        start, end = read_period(condition.period.start, lexicon), read_period(condition.period.end, lexicon)
        if start is None or end is None or start.first > end.last:
            return None
        return Span(start.first, end.last)
    value = condition.value.strip()
    if _YEAR_VALUE.fullmatch(value):
        first, last = date(int(value), 1, 1), date(int(value), 12, 31)
    elif (day := _iso_day(value)) is not None:
        first = last = day
    else:
        return None
    return {EQUALS: Span(first, last), ">=": Span(first, None), ">": Span(last + _ONE_DAY, None),
            "<=": Span(None, last), "<": Span(None, first - _ONE_DAY)}.get(condition.comparator)


def _model_period(part: Part, lexicon: Lexicon) -> Choice | None:
    """The model's period of a part: the one period its conditions of time give together (none: no time condition);
    None when one of them cannot be read or they leave no day."""
    spans = [_filter_span(condition, lexicon) for condition in part.filters if _is_time(condition, lexicon)]
    if not spans:
        return Choice(None, by=MODEL)
    if any(span is None for span in spans):
        return None
    first = max((span.first for span in spans if span is not None and span.first is not None), default=None)
    last = min((span.last for span in spans if span is not None and span.last is not None), default=None)
    if first is not None and last is not None and first > last:
        return None
    return Choice(Span(first, last), by=MODEL)


def _value(text: str, lexicon: Lexicon) -> str | None:
    """`text` as one value of a change: a year, or a day in ISO; None otherwise."""
    text = text.strip()
    if _YEAR_VALUE.fullmatch(text):
        return text
    read = read_period(text, lexicon)
    if read is None:
        return None
    if read.first == read.last:
        return read.first.isoformat()
    whole = read.first == date(read.first.year, 1, 1) and read.last == date(read.first.year, 12, 31)
    return str(read.first.year) if whole else None


def _model_change(part: Part, lexicon: Lexicon) -> Choice | None:
    """The model's old and new of a change (both empty: none); None when one of them is no one value."""
    if not part.old.strip() and not part.new.strip():
        return Choice(by=MODEL)
    old, new = _value(part.old, lexicon), _value(part.new, lexicon)
    return Choice(old=old, new=new, by=MODEL) if old is not None and new is not None else None


def _verbs(text: str, words: PeriodWords) -> list[re.Match[str]]:
    """The words of "change_verbs" in `text` used as a verb (reviews 2 and 3 of the strict years, 30.11.2026): none
    after a word of "noun_before" ("the change"); and the end, punctuation other than a hyphen, a number, a word of
    "after_change", or a word of "change_number" before a number follows it ("change between", "rose?", "increase in
    2019"), never a noun or a conjunction ("rose bushes", "rose-bushes", "rose and tulip beds", "the increase in")."""
    follow, number = _any(words.lists["after_change"]), _any(words.lists["change_number"])
    found = re.finditer(rf"{_any(words.lists['change_verbs'])}(?=\s*(?:$|[^\w\s-]|\d)|\s+{follow}|\s+{number}\s+\d)",
                        text, re.IGNORECASE)
    noun = re.compile(rf"{_any(words.lists['noun_before'])}\s+$", re.IGNORECASE)
    return [match for match in found if noun.search(text[:match.start()]) is None]


def _change_word(text: str, words: PeriodWords) -> bool:
    """True when `text` holds a word of "change_verbs" used as a verb (_verbs)."""
    return bool(_verbs(text, words))


def _program_change(expressions: tuple[Expression, ...], own: str,
                    words: PeriodWords) -> tuple[tuple[Choice, ...], bool]:
    """The candidates for the old and new of a change, and whether they are sure: the ends of its one range, sure after
    a word of "range_start" ("from 2015 to 2019") or with a verb of "change_verbs" in the part's own text `own`; its two
    values in calendar order, sure with such a verb; otherwise both orders, never sure."""
    verb = _change_word(own, words)
    if len(expressions) == 1 and expressions[0].ends is not None:
        old, new = expressions[0].ends
        opened = re.match(_any(words.lists["range_start"]), expressions[0].text, re.IGNORECASE) is not None
        both = (Choice(old=old, new=new), Choice(old=new, new=old))
        return ((both[0],), True) if opened or verb else (both, False)
    if len(expressions) == 2 and all(item.value for item in expressions):
        first, second = str(expressions[0].value), str(expressions[1].value)
        if first == second:
            return (), False
        if verb and len(first) == len(second):
            return (Choice(old=min(first, second), new=max(first, second)),), True
        return (Choice(old=first, new=second), Choice(old=second, new=first)), False
    return (), False


def _whole_list(expressions: tuple[Expression, ...]) -> Span | None:
    """The one period a list of times makes when each is closed and one follows the other without a gap; None
    otherwise."""
    if len(expressions) < 2 or any(len(item.readings) != 1 for item in expressions):
        return None
    spans = [item.readings[0] for item in expressions]
    if any(span.first is None or span.last is None for span in spans):
        return None
    if any(after.first != before.last + _ONE_DAY for before, after in zip(spans, spans[1:])
           if before.last is not None):
        return None
    return Span(spans[0].first, spans[-1].last)


def _empty(choice: Choice) -> bool:
    return choice.span is None and not choice.old and not choice.new


def _same(one: Choice, other: Choice) -> bool:
    return (one.span, one.old, one.new) == (other.span, other.old, other.new)


def _decide(part: Part, given: PartTimes, anywhere: bool, question: str, own: str, lexicon: Lexicon) -> PartDecision:
    """The decision of one part, `anywhere` telling whether `question` has any time expression; `own` is the part's
    own text, where its word of change must be."""
    change = part.op in _CHANGE_OPS
    model = _model_change(part, lexicon) if change else _model_period(part, lexicon)
    found = PartDecision(given.part, part.op, given.expressions, given.shared, (), model, KEPT)
    if part.depends_on and not change:
        return replace(found, decision=DEPENDENT)
    # Only the time column's condition is ever replaced: conditions of two columns are never merged into one.
    if len({" ".join(item.column.casefold().split()) for item in part.filters if _is_time(item, lexicon)}) > 1:
        return replace(found, reason="several_time_columns")
    if not given.expressions:
        if anywhere:
            return replace(found, reason="no_expression_in_part")
        if model is None:
            return replace(found, reason="unread_model")
        return replace(found, decision=NONE) if _empty(model) else replace(found, decision=PICK,
                                                                           options=(Choice(None), model))
    ordered = True
    if change:
        words = lexicon.question_periods
        assert words is not None
        candidates, ordered = _program_change(given.expressions, own, words)
    elif any(item.listed for item in given.expressions):
        whole = _whole_list(given.expressions)
        if whole is None:
            return replace(found, reason="list")
        candidates = (Choice(whole),)
    elif all(item.readings for item in given.expressions):
        candidates = tuple(dict.fromkeys(Choice(span) for item in given.expressions for span in item.readings))
    else:
        candidates = ()
    if not candidates:
        return replace(found, reason="unread_expression")
    found = replace(found, candidates=candidates)
    # The program is sure only of explicit time phrases, never of a list; on weaker evidence it never adds a condition
    # the model has not.
    listed = not change and any(item.listed for item in given.expressions)
    # A part given every expression may get one that is not its own (a SHARE's denominator): never sure.
    explicit = all(item.explicit for item in given.expressions)
    sure = explicit and not listed and ordered and not given.shared
    if not sure and (model is None or _empty(model)):
        reason = ("list" if listed else "change_order" if not ordered else "shared" if given.shared
                  else "weak_evidence")
        return replace(found, reason=reason)
    if listed and _same(model, candidates[0]):
        return replace(found, decision=AGREE, chosen=model)
    if listed:
        return replace(found, decision=PICK, options=(*candidates, model))
    if len(candidates) == 1 and (model is None or _empty(model)):
        return replace(found, decision=PROGRAM, chosen=candidates[0])
    if len(candidates) == 1 and _same(model, candidates[0]):
        return replace(found, decision=AGREE, chosen=model)
    other = (model,) if model is not None and not _empty(model) and not any(
        _same(model, item) for item in candidates) else ()
    return replace(found, decision=PICK, options=(*candidates, *other))


def decide_periods(reading: Understanding, question: str, context: str, lexicon: Lexicon, *,
                   part_words: tuple[str, ...], date_orders: frozenset[str] = frozenset(),
                   years: tuple[int, int] | None = None) -> tuple[PartDecision, ...]:
    """The decision of each part of `reading` from the time expressions of `question`, read with the conventions of
    `context` and the source's date orders, within the plausible `years`."""
    expressions = read_expressions(question, lexicon, read_conventions(context, lexicon, date_orders), years=years)
    given = assign_expressions(reading, question, expressions, part_words)
    owns = _part_texts(question, len(reading.parts), part_words)
    return tuple(_decide(part, times, bool(expressions), question, own, lexicon)
                 for part, times, own in zip(reading.parts, given, owns))


def _part_texts(question: str, count: int, part_words: tuple[str, ...]) -> list[str]:
    """The own text of each of `count` parts: the shared first piece and the part's piece when the pieces match the
    parts one to one, else the whole question."""
    head, pieces = _pieces(question, part_words)
    if count == 1 or len(pieces) != count:
        return [question] * count
    lead = question[slice(*head)] + " " if head is not None else ""
    return [lead + question[slice(*piece)] for piece in pieces]


def _whole_year(span: Span) -> bool:
    return (span.first is not None and span.last is not None and span.first == date(span.first.year, 1, 1)
            and span.last == date(span.first.year, 12, 31))


def _span_filter(column: str, span: Span) -> Filter:
    """A condition of time for `span` as the model writes one: a year, a day, a period, or an open bound."""
    if span.first is not None and span.last is not None:
        if _whole_year(span):
            return Filter(column, str(span.first.year))
        if span.first == span.last:
            return Filter(column, span.first.isoformat())
        return Filter(column, "", Period(span.first.isoformat(), span.last.isoformat()))
    if span.first is not None:
        return Filter(column, span.first.isoformat(), comparator=">=")
    assert span.last is not None
    return Filter(column, span.last.isoformat(), comparator="<=")


def _with_period(filters: tuple[Filter, ...], span: Span | None, lexicon: Lexicon,
                 words: PeriodWords) -> tuple[Filter, ...]:
    """`filters` with `span` in place of every condition of time, at the first one with its column; added at the end
    with the lexicon's column phrase when there is none. No span drops them."""
    times = [index for index, condition in enumerate(filters) if _is_time(condition, lexicon)]
    if span is None:
        return tuple(condition for index, condition in enumerate(filters) if index not in times)
    if not times:
        return (*filters, _span_filter(words.year_column if _whole_year(span) else words.date_column, span))
    new = _span_filter(filters[times[0]].column, span)
    return tuple(new if index == times[0] else condition for index, condition in enumerate(filters)
                 if index == times[0] or index not in times)


def _still_unread(reading: Understanding, lexicon: Lexicon) -> bool:
    """True when a condition of time of `reading`, included or excluded, still cannot be read."""
    return any(_time_like(condition, lexicon) and _filter_span(condition, lexicon) is None
               for part in reading.parts for condition in part.filters)


def apply_periods(reading: Understanding, decisions: tuple[PartDecision, ...], lexicon: Lexicon,
                  marks: tuple[str, ...]) -> tuple[Understanding, tuple[str, ...]]:
    """`reading` with each chosen period of the program in place, and `marks` with period_program (a sure reading),
    period_picked (one the model picked) and period_ambiguous (a part that keeps the model's period for doubt);
    period_unread goes when no condition of time is left unread."""
    words = lexicon.question_periods
    assert words is not None
    parts, added = list(reading.parts), []
    for item in decisions:
        part, chosen = parts[item.part - 1], item.chosen
        if item.decision == KEPT and item.reason in _DOUBT:
            added.append("period_ambiguous")
        if chosen is None or chosen.by == MODEL or item.decision not in (PROGRAM, PICK):
            continue
        parts[item.part - 1] = (replace(part, old=chosen.old, new=chosen.new) if item.op in _CHANGE_OPS
                                else replace(part, filters=_with_period(part.filters, chosen.span, lexicon, words)))
        added.append("period_program" if item.decision == PROGRAM else "period_picked")
    fixed = replace(reading, parts=tuple(parts))
    kept = [mark for mark in marks if mark != "period_unread" or _still_unread(fixed, lexicon)]
    return fixed, tuple(dict.fromkeys((*kept, *added)))


@dataclass
class PeriodCounters:
    """The calls and generated tokens of the pick, the code of each failed attempt, and the decision of each part."""
    calls: int = 0
    tokens: int = 0
    failures: list[str] = field(default_factory=list)
    decisions: list[PartDecision] = field(default_factory=list)


def settle_periods(question: Question, reading: Understanding, marks: tuple[str, ...], lexicon: Lexicon,
                   prompts: Prompts, server: ModelServer, budget: QuestionBudget, *, cap: Callable[[], int | None],
                   attempts: int, part_words: tuple[str, ...], packing: PackingSettings,
                   date_orders: frozenset[str] = frozenset(), log: RunLog | None = None,
                   sleep: Callable[[float], None] = time.sleep, years: tuple[int, int] | None = None
                   ) -> tuple[Understanding, tuple[str, ...], PeriodCounters]:
    """`reading` with the program's periods and the model's picks, its marks, and the counters of the phase. The parts
    to pick go in one call without thinking, within `cap` (None: no room outside the fallback's reserve), asked again
    while `attempts` last when the reply is no pick of every part. A spent budget, a prompt over the context or a
    refused request ends the pick; an unavailable server is left to the run."""
    found = PeriodCounters()
    decisions = decide_periods(reading, question.question, question.context, lexicon, part_words=part_words,
                               date_orders=date_orders, years=years)
    asked = {item.part: _shuffled(question.id, item) for item in decisions if item.decision == PICK}
    picks: dict[int, str] | None = None
    if asked:
        calls, tokens = budget.calls, budget.tokens
        named = {index: f"{part.op} {part.measure}".strip() for index, part in enumerate(reading.parts, start=1)}
        parts = _parts_text(asked, {item.part: item for item in decisions}, named)
        picks = _ask(question, asked, parts, prompts, server, budget, cap=cap, attempts=attempts, packing=packing,
                     failures=found.failures, log=log, sleep=sleep)
        found.calls, found.tokens = budget.calls - calls, budget.tokens - tokens
    found.decisions = [_picked(item, asked.get(item.part, ()), picks) for item in decisions]
    fixed, marked = apply_periods(reading, tuple(found.decisions), lexicon, marks)
    return fixed, marked, found


def _option_text(choice: Choice) -> str:
    """An option as the prompt shows it."""
    if choice.old or choice.new:
        return f"old {choice.old}, new {choice.new}"
    span = choice.span
    if span is None:
        return "no time condition"
    if span.first is not None and span.last is not None:
        return f"from {span.first.isoformat()} to {span.last.isoformat()}"
    if span.first is not None:
        return f"from {span.first.isoformat()} (no end)"
    assert span.last is not None
    return f"up to {span.last.isoformat()} (no start)"


def _shuffled(question_id: str, item: PartDecision) -> tuple[Choice, ...]:
    """The options of a part in the order of their letters: shuffled by the question's ID, the same every time."""
    def key(choice: Choice) -> str:
        return hashlib.sha256(f"{question_id}\0{item.part}\0{choice.by}\0{_option_text(choice)}".encode()).hexdigest()
    return tuple(sorted(item.options, key=key))


def _parts_text(asked: dict[int, tuple[Choice, ...]], decisions: dict[int, PartDecision], reading_parts: dict[int, str]
                ) -> str:
    blocks = []
    for part, options in asked.items():
        said = ", ".join(f'"{item.text}"' for item in decisions[part].expressions) or "no words of time"
        lines = [f"Part {part} ({reading_parts[part]}): {said}"]
        lines += [f"{_LETTERS[index]}: {_option_text(choice)}" for index, choice in enumerate(options)]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _read_picks(raw: str, asked: dict[int, tuple[Choice, ...]]) -> dict[int, str]:
    """The letter or "none" of every asked part in the reply `raw`; OutputError with a short code otherwise."""
    data = read_json(raw)
    found: dict[int, str] = {}
    for part, options in asked.items():
        value = data.get(str(part))
        if value is None:
            raise OutputError("missing_field")
        said = value.strip() if isinstance(value, str) else ""
        said = _NO_PICK if said.lower() == _NO_PICK else said.upper()
        if said != _NO_PICK and said not in _LETTERS[:len(options)]:
            raise OutputError("bad_pick")
        found[part] = said
    return found


def _schema(asked: dict[int, tuple[Choice, ...]]) -> dict:
    """The JSON schema of the reply: every asked part with one of its letters or "none"."""
    return {"type": "object",
            "properties": {str(part): {"type": "string", "enum": [*_LETTERS[:len(options)], _NO_PICK]}
                           for part, options in asked.items()},
            "required": [str(part) for part in asked], "additionalProperties": False}


def _ask(question: Question, asked: dict[int, tuple[Choice, ...]], parts: str, prompts: Prompts, server: ModelServer,
         budget: QuestionBudget, *, cap: Callable[[], int | None], attempts: int, packing: PackingSettings,
         failures: list[str], log: RunLog | None, sleep: Callable[[float], None]) -> dict[int, str] | None:
    """The model's pick of every asked part, or None; each failed attempt's code goes into `failures`."""
    system, schema = prompts.fill("period_pick_system"), _schema(asked)

    def estimate(messages: list[dict]) -> int:
        return sum(estimate_tokens(message["content"], packing) for message in messages)

    previous = EMPTY
    try:
        for attempt in range(1, attempts + 1):
            limit = cap()
            if limit is None:
                failures.append(NO_ROOM)
                return None
            user = prompts.fill("period_pick", question=question_text(question), parts=parts, attempt=str(attempt),
                                attempts=str(attempts), previous=previous)
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            try:
                reply = budgeted_chat(server, budget, messages, schema, estimate, log=log, sleep=sleep, cap=limit,
                                      think=False, stage=STAGE)
                if reply.done_reason == LENGTH:
                    raise OutputError(LENGTH)
                return _read_picks(reply.content, asked)
            except ServerProtocolError:
                previous = "protocol_error"
            except OutputError as error:
                previous = error.code
            failures.append(previous)
    except (BudgetExceeded, ContextOverflow, ServerRequestError) as error:
        failures.append(next(code for kind, code in _STOPS if isinstance(error, kind)))
    return None


def _picked(item: PartDecision, options: tuple[Choice, ...], picks: dict[int, str] | None) -> PartDecision:
    """`item` after the pick: the picked option holds; "none" or no pick keeps the model's period."""
    if item.decision != PICK:
        return item
    item = replace(item, options=options)
    said = (picks or {}).get(item.part)
    if said is None or said == _NO_PICK:
        return replace(item, decision=KEPT, reason="no_pick", pick=said or "")
    return replace(item, chosen=options[_LETTERS.index(said)], pick=said)


def period_counters(found: PeriodCounters) -> dict[str, object]:
    """The counters of the phase for the run log: its calls, generated tokens, failed attempts, and each part's
    decision."""
    return {"period_calls": found.calls, "period_tokens": found.tokens, "period_failures": list(found.failures),
            "period_decisions": [item.decision for item in found.decisions]}


def _day_text(when: date | None) -> str | None:
    return None if when is None else when.isoformat()


def _choice_trace(choice: Choice | None) -> dict[str, object] | None:
    if choice is None:
        return None
    if choice.old or choice.new:
        return {"by": choice.by, "old": choice.old, "new": choice.new}
    span = choice.span
    return {"by": choice.by, "period": None if span is None else [_day_text(span.first), _day_text(span.last)]}


def trace_periods(found: PeriodCounters) -> dict[str, object]:
    """The phase for the trace of a dev run, to score phase 4: its calls, tokens and failures, and per part (from 1)
    its op, whether it was given every expression ("shared"), the expressions with their kind, open word and readings
    ([first, last], null for an open end), the candidates, the model's reading ("unread" when it cannot be read), the
    decision with its reason, the options with their letters, the pick and the choice that holds (null: the reading
    stays)."""
    return {"calls": found.calls, "tokens": found.tokens, "failures": list(found.failures),
            "parts": [{"part": item.part, "op": item.op, "shared": item.shared,
                       "expressions": [{"text": expression.text, "kind": expression.kind, "bound": expression.bound,
                                        "readings": [[_day_text(span.first), _day_text(span.last)]
                                                     for span in expression.readings]}
                                       for expression in item.expressions],
                       "candidates": [_choice_trace(choice) for choice in item.candidates],
                       "model": _choice_trace(item.model) if item.model is not None else "unread",
                       "decision": item.decision, "reason": item.reason,
                       "options": [{"letter": _LETTERS[index], **(_choice_trace(choice) or {})}
                                   for index, choice in enumerate(item.options)],
                       "pick": item.pick, "chosen": _choice_trace(item.chosen)}
                      for item in found.decisions]}
