"""The program's corrections of the model's reading (package D1, 25.11.2026), without any model. Each change is a mark
(a short code for the counters).

The model's period is never replaced (the owner's decision of 26.11.2026, "Yes, only mark"), and the program gives no
note on a period from the words of the question (the owner's decision of 26.11.2026, "remove them"; review 6 of D1):
four reviews in a row found such notes claiming more than the program had read. It only puts the model's own dates in
ISO, and only a text that is one period as a whole (read_period; the owner's decision of 26.11.2026, "1, whole text or
nothing", review 9 of D1): a text with any other word ("end of 2019", "Park Zena Borec in 2019") stays as written. An
open text of the model ("before 2015", "since 1 February 2008", "since 13/2/2008", "from 2015 onwards", "until between
2015 and 2019"; is_open) is never changed, whatever the comparator (the owner's decision of 27.11.2026; review 11 of
D1): whether its word takes its own end in is not sure ("after 2015" with >= would let 2015 in, "since 2015" with >
would leave it out, and "until" and "by" may go either way), so it stays exactly as written, as a value or in a period,
and is only marked period_unread. Nothing of the model's text is ever dropped (review 12 of D1), but for one part by
design: period_bound drops the side of the period its comparator does not take, because that is what the comparator
means (review 13 of D1):
  period_bound      a period with an open comparator (>=, >, <, <=) becomes the model's own bound date, the start of
                    its period for >= and <, its end for > and <=, only when every side the model wrote is one period
                    read_period reads; an empty side, or one that is as a whole a word of [periods] open_end ("today",
                    "present"; the decision of 27.11.2026), names no bound there. A side that is an open text, cannot
                    be read or is any other text ("the first half of 2019", "until today"), and two read sides that
                    run backwards ("2019" to "2015"; review 13 of D1), keep the whole filter as written
  period_iso        a period put in ISO
  period_unread     a period of the model that cannot be read, closed or open ("the first half of 2015" included), and
                    an open text anywhere, as a value or in a period: kept as written. Only for the log; the model never
                    sees it
  value_period      a value that is a month, quarter or range becomes the filter's period; a value with another word
                    stays as written, without a mark
  date_iso          a value that is one day (in words, or with a part above 12) in ISO; a date in numbers that cannot be
                    read surely ("1/7/2007") stays as written
  number_plain      a value that is one number, with or without a unit, without its thousands separators
                    ("1,234,567", "1.234,5"); "2.862", "070.123.456", "100,200,300" and text around a number stay
  unit              a unit in the data's spelling ("square metres" is m²)
  polarity_mismatch an included value the question writes right after an exclude phrase, while no filter of the
                    reading excludes it: it stays included (the owner's decision of 26.11.2026, "only mark") and the
                    part gets the note "the question says: ..." with the words of the question
  depends_added     a part whose part/whole, old/new or comparison names another part (by number, or as its entity)
                    depends on it
  op_mismatch       a part's op the question does not name, while it names others: the op stays (the owner's
                    decision of 26.11.2026, "only mark") and the part gets the note "the question says: ..." with the
                    op phrases as the question writes them; an op phrase counts only where it names one single op,
                    never right after a word of [ops_unclear] after ("by how many ... exceed") or with a word of
                    [ops_unclear] ratio after it in its clause ("average speed", "benches per park"; review 4 of D1)
An op without phrases (VALUE, LIST, COMPARE) and a part another part depends on are never marked. A phrase of [ops_any]
never marks an op, and a part with an op it may name is never marked ("how many" is a count, a sum, a change or a
share; review 5 of D1).
"""

import re
from dataclasses import replace
from datetime import date

from genai_skopje.answering.lexicon import EQUALS, Lexicon, find_phrases, phrase_pattern
from genai_skopje.answering.periods import is_open, read_period
from genai_skopje.answering.understanding import EXCLUDE, INCLUDE, Compare, Filter, Part, Period, Understanding

_NUMBER_RE = re.compile(r"\d[\d.,]*\d")
# The comparators of an open bound, and those of a lower bound, read from the start of the model's period.
_OPEN_COMPARATORS = (">=", ">", "<", "<=")
_LOWER = (">=", ">")
_BARE_YEAR_RE = re.compile(r"\d{4}")
# A part named by its number: "2", "(2)", "#2", "part 2".
_REFERENCE_RE = re.compile(r"\(?\s*(?:#|part\s*)?(\d+)\s*\)?", re.IGNORECASE)
_EXPLICIT_RE = re.compile(r"\(\s*\d+\s*\)|#\s*\d+|part\s*\d+", re.IGNORECASE)


def _plain_number(token: str) -> str:
    """`token` without thousands separators; as written when it may be no number: a leading zero (a code such as
    070.123.456), or comma groups whose first group has three digits and no decimals (a list such as 100,200,300)."""
    dots, commas = token.count("."), token.count(",")
    if token.startswith("0"):
        return token
    if dots and commas:
        decimal = "." if token.rfind(".") > token.rfind(",") else ","
    elif dots > 1 or commas > 1:
        decimal = "," if dots else "."
    else:
        return token
    thousands = "," if decimal == "." else "."
    whole, _, fraction = token.rpartition(decimal) if decimal in token else (token, "", "")
    groups = whole.split(thousands)
    if not 1 <= len(groups[0]) <= 3 or any(len(group) != 3 for group in groups[1:]):
        return token
    if thousands == "," and not fraction and len(groups[0]) == 3:
        return token
    return "".join(groups) + (f".{fraction}" if fraction else "")


def _exact_value(value: str, lexicon: Lexicon, marks: list[str]) -> str:
    """`value` with its units as the data writes them, and without the thousands separators of its number when the
    whole value is one number, with or without a unit (review 1 of D1, 26.11.2026)."""
    number = _NUMBER_RE.match(value.strip())
    rest = value.strip()[number.end():].strip() if number is not None else ""
    one = number is not None and (not rest or any(table == "units" and start == 0 and end == len(rest)
                                                  for table, _, start, end in find_phrases(lexicon, rest)))
    plain = value.replace(number[0], _plain_number(number[0]), 1) if one and number is not None else value
    if plain != value:
        marks.append("number_plain")
    units = [(start, end, unit) for table, unit, start, end in find_phrases(lexicon, plain) if table == "units"]
    for start, end, unit in reversed(units):
        plain = f"{plain[:start]}{unit}{plain[end:]}"
    if units:
        marks.append("unit")
    return plain


def _iso(dates: tuple[date, date]) -> Period:
    return Period(dates[0].isoformat(), dates[1].isoformat())


def _model_dates(period: Period, lexicon: Lexicon) -> tuple[date, date] | None:
    start, end = read_period(period.start, lexicon), read_period(period.end, lexicon)
    return (start[0], end[1]) if start is not None and end is not None and start[0] <= end[1] else None


def _side(text: str, lexicon: Lexicon) -> str:
    """`text`, or "" when it is as a whole one word of [periods] open_end ("today", "present"; the decision of
    27.11.2026): such a side names no bound there, as an empty side does."""
    return "" if text.strip().lower() in lexicon.phrases["periods"]["open_end"] else text


def _fix_bound(condition: Filter, lexicon: Lexicon, marks: list[str]) -> Filter:
    """A period with an open comparator as the model's own bound date: the start of the period for >= and <, its end
    for > and <=. No period of the question is ever put in its place (review 3 of D1, 26.11.2026). Only when every
    side the model wrote is one period read_period reads, an empty side ("") or one open_end word ("today"; the
    decision of 27.11.2026) naming no bound there; a side that is an open text, cannot be read or is any other text
    ("since 13/2/2008", "the first half of 2019", "until today") keeps the whole filter as written and is only marked
    (review 12 of D1), and so do two read sides that run backwards ("2019" to "2015"), as a closed period does
    (review 13 of D1)."""
    assert condition.period is not None
    comparator = condition.comparator
    sides = (_side(condition.period.start, lexicon), _side(condition.period.end, lexicon))
    start, end = (read_period(text, lexicon) if text else None for text in sides)
    dates = start if comparator in _LOWER else end
    backwards = start is not None and end is not None and start[0] > end[1]
    if dates is None or backwards or any(text and read is None for text, read in zip(sides, (start, end))):
        marks.append("period_unread")
        return condition
    when = dates[0] if comparator in (">=", "<") else dates[1]
    marks.append("period_bound")
    return replace(condition, value=when.isoformat(), period=None)


def _fix_period(period: Period, lexicon: Lexicon, marks: list[str]) -> Period:
    """The model's period, in ISO when it can be read; never replaced (the owner's decision of 26.11.2026, "Yes, only
    mark"). One that cannot be read is only marked."""
    model = _model_dates(period, lexicon)
    if model is None:
        marks.append("period_unread")
        return period
    own = _iso(model)
    if own != period:
        marks.append("period_iso")
    return own


def _excluded(value: str, question: str, lexicon: Lexicon) -> str:
    """The words of `question` from an exclude phrase to `value` right after it ("non-residential"); "" when there
    are none, or `value` holds an exclude phrase itself."""
    words = value.split()
    if not words or any(table == "polarity" for table, _, _, _ in find_phrases(lexicon, value)):
        return ""
    pattern = re.compile(r"\s*" + r"\s+".join(re.escape(word) for word in words) + r"(?!\w)", re.IGNORECASE)
    for _, _, start, end in (found for found in find_phrases(lexicon, question)
                             if found[0] == "polarity" and found[1] == EXCLUDE):
        after = pattern.match(question, end)
        if after is not None:
            return question[start:after.end()]
    return ""


def _polarity(parts: tuple[Part, ...], question: str, lexicon: Lexicon, marks: list[str]) -> tuple[Part, ...]:
    """Each part with a note for an included value the question excludes, unless the reading excludes it too."""
    def key(value: str) -> str:
        return " ".join(value.casefold().split())

    excluded = {key(condition.value) for part in parts for condition in part.filters
                if condition.polarity == EXCLUDE and condition.value}
    fixed: list[Part] = []
    for part in parts:
        said = [found for condition in part.filters
                if condition.period is None and condition.polarity == INCLUDE and key(condition.value) not in excluded
                and (found := _excluded(condition.value, question, lexicon))]
        if said:
            marks.append("polarity_mismatch")
            part = replace(part, notes=(*part.notes, *(f"the question says: {text}" for text in said)))
        fixed.append(part)
    return tuple(fixed)


def _fix_filter(condition: Filter, lexicon: Lexicon, marks: list[str]) -> Filter:
    if condition.period is None and is_open(condition.value, lexicon):
        marks.append("period_unread")
        return condition
    if condition.period is None:
        dates = read_period(condition.value, lexicon)
        if dates is not None and dates[0] == dates[1]:
            if dates[0].isoformat() != condition.value:
                marks.append("date_iso")
            condition = replace(condition, value=dates[0].isoformat())
        elif (dates is not None and condition.comparator in (EQUALS, "between")
              and not _BARE_YEAR_RE.fullmatch(condition.value.strip())):
            marks.append("value_period")
            condition = replace(condition, value="", period=_iso(dates))
        else:
            condition = replace(condition, value=_exact_value(condition.value, lexicon, marks))
    if condition.period is not None and condition.comparator in _OPEN_COMPARATORS:
        return _fix_bound(condition, lexicon, marks)
    if condition.period is not None:
        return replace(condition, period=_fix_period(condition.period, lexicon, marks))
    return condition


def _fix_part(part: Part, lexicon: Lexicon, marks: list[str]) -> Part:
    return replace(part, filters=tuple(_fix_filter(condition, lexicon, marks) for condition in part.filters))


def _reference(text: str, parts: tuple[Part, ...], index: int, *, bare: bool) -> int | None:
    """The part (from 1) `text` names, other than part `index`: by its number (a bare number only when `bare`), or as
    the entity of exactly one other part."""
    number = _REFERENCE_RE.fullmatch(text.strip())
    if number is not None and (bare or _EXPLICIT_RE.fullmatch(text.strip())):
        found = int(number[1])
        return found if 1 <= found <= len(parts) and found != index else None
    wanted = " ".join(text.casefold().split())
    named = [other for other, part in enumerate(parts, start=1)
             if other != index and wanted and " ".join(part.entity.casefold().split()) == wanted]
    return named[0] if len(named) == 1 else None


def _dependencies(parts: tuple[Part, ...], marks: list[str]) -> tuple[Part, ...]:
    fixed: list[Part] = []
    for index, part in enumerate(parts, start=1):
        compare = part.compare or Compare("", "", "")
        named = [_reference(text, parts, index, bare=True) for text in (part.part, part.whole, part.old, part.new)]
        named += [_reference(text, parts, index, bare=False) for text in (compare.lhs, compare.rhs)]
        added = [found for found in named if found is not None and found not in part.depends_on]
        if added:
            marks.append("depends_added")
            part = replace(part, depends_on=tuple(sorted({*part.depends_on, *added})))
        fixed.append(part)
    return tuple(fixed)


def _phrase(text: str) -> str:
    return " ".join(text.lower().split())


def _one_op(question: str, start: int, end: int, lexicon: Lexicon) -> bool:
    """False when the op phrase from `start` to `end` names no single op where it stands (review 4 of D1,
    26.11.2026): a phrase of [ops_any] ("how many", review 5), right after a word of [ops_unclear] after ("by how
    many"), or with a word of [ops_unclear] ratio after it in its clause ("average speed", "benches per park")."""
    if _phrase(question[start:end]) in lexicon.op_any:
        return False
    after = "|".join(map(phrase_pattern, lexicon.op_after))
    ratio = "|".join(map(phrase_pattern, lexicon.op_ratio))
    clause = re.split(r"[,;:.?!]", question[end:], maxsplit=1)[0]
    return (re.search(rf"(?:{after})\s*$", question[:start], re.IGNORECASE) is None
            and re.search(ratio, clause, re.IGNORECASE) is None)


def _ops(parts: tuple[Part, ...], question: str, lexicon: Lexicon, marks: list[str]) -> tuple[Part, ...]:
    """Each part with a note for an op the question does not name while it names others; a part with an op a phrase
    of [ops_any] may name ("how many" is a count, a sum, a change or a share) is never marked (review 5 of D1)."""
    phrases = [(name, question[start:end], start, end) for table, name, start, end in find_phrases(lexicon, question)
               if table == "ops"]
    found = [(name, text) for name, text, start, end in phrases if _one_op(question, start, end, lexicon)]
    named = {name for name, _ in found}
    maybe = {op for _, text, _, _ in phrases for op in lexicon.op_any.get(_phrase(text), ())}
    inputs = {index for part in parts for index in part.depends_on}
    fixed: list[Part] = []
    for index, part in enumerate(parts, start=1):
        if (named and part.op not in named | maybe and lexicon.phrases["ops"].get(part.op)
                and index not in inputs):
            marks.append("op_mismatch")
            said = ", ".join(dict.fromkeys(text for _, text in found))
            part = replace(part, notes=(*part.notes, f"the question says: {said}"))
        fixed.append(part)
    return tuple(fixed)


def correct_understanding(reading: Understanding, question: str,
                          lexicon: Lexicon) -> tuple[Understanding, tuple[str, ...]]:
    """`reading` corrected by the program from `question`, with the marks of what changed or stays doubtful, each
    once."""
    marks: list[str] = []
    parts = tuple(_fix_part(part, lexicon, marks) for part in reading.parts)
    parts = _ops(_dependencies(_polarity(parts, question, lexicon, marks), marks), question, lexicon, marks)
    return replace(reading, parts=parts), tuple(dict.fromkeys(marks))
