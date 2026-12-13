"""The deterministic checks of an answer (package A, 25.11.2026), without any model.

answer_problems gives the codes of what is wrong with an answer. Hard codes mark an answer that is surely wrong:
  empty        nothing but spaces and punctuation
  sql_text     a SQL query instead of an answer: "WITH name AS (", or SELECT ... FROM with "*", an aggregate or
               DISTINCT, or with plain columns at the start of a line or before WHERE, ORDER BY and the like
A bare Yes or No is never a problem (decision of 25.11.2026).
Soft codes mark an answer that breaks the Context or the question:
  decimals_exceeded   a number with more decimals than the Context asks for
  missing_sign        a sign is asked for, and no number has one and no word gives the direction
  share_out_of_range  a share, percentage or proportion of something below 0 % or above 100 %
  count_not_integer   "how many" of things answered with a negative or fractional number
  year_as_value       the only number is a year of the question, which asks for a number and not for a year
  type_mismatch       a percentage is expected and the answer has no number (package B, 25.11.2026)
  number_not_from_sql SQL returned rows and the main number of the answer is in no SQL result (number_not_from_sql,
                      on the SQL route; package B)
  gave_up_with_rows   SQL returned rows and the answer gives up (gave_up_with_rows, on the SQL route; package B)
  share_whole_or_none a share is asked for and every percentage of the answer is exactly 100 % or 0 % (with
                      `share_words`; package B2, 27.11.2026)
Years, numbers of the question, codes, dates and times are never taken as values. The answer is only checked, never
rewritten (decision of 25.11.2026).

date_notes gives every full date of a question and its Context ("Tuesday 8 December 2026", "8 December 2026",
"December 8, 2026", "2026-12-08") in exact form, "2026-12-08 = 20261208, Tuesday", and says when a weekday named with
the date is not the date's own. Impossible dates are left out.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from typing import TYPE_CHECKING

from genai_skopje.sql.multipart import ContextConventions

if TYPE_CHECKING:
    from genai_skopje.answering.config import AnsweringSettings

EMPTY = "empty"
SQL_TEXT = "sql_text"
HARD_CODES = (EMPTY, SQL_TEXT)
_SELECT_RE = re.compile(r"\bselect\s+(?P<distinct>distinct\s+)?(?P<cols>[^;]{1,300}?)\s+from\s+[\w.\"`\[\]]+"
                        r"(?P<rest>[^\n]*)", re.IGNORECASE)
_WITH_RE = re.compile(r"\bwith\s+[\w\"`]+(?:\s*\([^)]*\))?\s+as\s*\(", re.IGNORECASE)
# Columns only SQL writes: "*" or an aggregate call.
_SQL_COLUMNS_RE = re.compile(r"\*|\b(?:count|sum|avg|min|max|total|group_concat|round)\s*\(", re.IGNORECASE)
_IDENTIFIERS_RE = re.compile(r"[\w.\"`\[\]]+(?:\s*,\s*[\w.\"`\[\]]+)*")
_SQL_CLAUSE_RE = re.compile(r"\s*(?:where|group\s+by|order\s+by|limit|join|inner|left|having|union)\b", re.IGNORECASE)

DECIMALS_EXCEEDED = "decimals_exceeded"
MISSING_SIGN = "missing_sign"
SHARE_OUT_OF_RANGE = "share_out_of_range"
COUNT_NOT_INTEGER = "count_not_integer"
YEAR_AS_VALUE = "year_as_value"
TYPE_MISMATCH = "type_mismatch"
NUMBER_NOT_FROM_SQL = "number_not_from_sql"
GAVE_UP_WITH_ROWS = "gave_up_with_rows"
SHARE_WHOLE_OR_NONE = "share_whole_or_none"
# The kinds of expected answer the checks read (package B, 25.11.2026).
EXPECTED_COUNT = "count"
EXPECTED_PERCENTAGE = "percentage"
# A number standing alone: not part of a code, a date (2024-12-08, 8.12.2024) or a time (10:30); English thousands.
_NUMBER_RE = re.compile(r"(?<![\w.,/:+\-−])(?P<sign>[+\-−])?(?P<whole>\d{1,3}(?:,\d{3})+|\d+)"
                        r"(?:\.(?P<frac>\d+))?(?![\w]|[.,/:\-]\d)(?P<pct>\s*%|\s+per\s*cent\b|\s+percent\b)?",
                        re.IGNORECASE)
# A number of a share as above, and with a decimal comma too ("0,00 %", "0,0"); a comma before three digits stays
# English thousands (review 1 of package B2, 27.11.2026).
_SHARE_NUMBER_RE = re.compile(r"(?<![\w.,/:+\-−])(?P<sign>[+\-−])?(?P<whole>\d{1,3}(?:,\d{3})+|\d+)"
                              r"(?:[.,](?P<frac>\d+))?(?![\w]|[.,/:\-]\d)(?P<pct>\s*%|\s+per\s*cent\b|\s+percent\b)?",
                              re.IGNORECASE)
_FIRST_YEAR, _LAST_YEAR = 1800, 2100
# The end of a sentence: a stop before a space or the end, or a line break.
_SENTENCE_END_RE = re.compile(r"[.!?](?=\s|$)|\n")
_CLOSE = 1e-9
_SIGN_ASKED_RE = re.compile(r"\bwith\s+(?:its|the|a|their)\s+sign\b|\binclud\w*\s+the\s+sign\b|\+/-|±"
                            r"|\bsigned\s+(?:\w+\s+)?(?:difference|change|value|number|percentage|amount|result)\b",
                            re.IGNORECASE)
_DIRECTION_RE = re.compile(r"\b(?:increas\w*|decreas\w*|rose|rise[sn]?|risen|rising|fell|fall(?:s|en|ing)?|grew"
                           r"|grow(?:s|n|th|ing)?|drop(?:s|ped|ping)?|declin\w*|lower|reduc\w*|down|less|fewer"
                           r"|higher|more|up)\b", re.IGNORECASE)
# Only "what share/proportion/percentage of" a whole is bounded by 0 and 100 %: not a change or difference of a
# share, and not a share of a target, plan, budget or the like, which may pass 100 %.
_SHARE_RE = re.compile(r"\bwhat\s+(?:(?:is|was|are|were)\s+the\s+)?(?:share|percentage|proportion|per\s*cent)\s+of\b",
                       re.IGNORECASE)
_SHARE_UNBOUNDED_RE = re.compile(r"\b(?:chang\w*|differ\w*|increas\w*|decreas\w*|grow\w*|grew|ris\w*|rose|fall\w*"
                                 r"|fell|drop\w*|by\s+how\s+much|target\w*|goal\w*|plan\w*|budget\w*|quota\w*"
                                 r"|forecast\w*|capacity|baseline)\b", re.IGNORECASE)
_HOW_MANY_RE = re.compile(r"\bhow\s+many\s+(?P<noun>\w+)", re.IGNORECASE)
# An answer Yes or No: the word, bold or not ("**Yes**"), then a stop, a dash or the end; "No data ..." is no such
# answer (review 2, 25.11.2026).
_YES_NO_ANSWER_RE = re.compile(r"\W*(?:yes|no|да|не)[*_]*\s*(?:[,.;:!\-–—]|$)", re.IGNORECASE)
_NUMBER_OF_RE = re.compile(r"\b(?:number|count)\s+of\s+(?:the\s+)?(?P<noun>\w+)", re.IGNORECASE)
# A count asked in a scale or a unit, read in the question and its Context, need not be a whole number of 0 or more;
# "thousands" before a word of check_format_words ("thousands separator") names a format, not a scale (decision of
# 30.11.2026; the words come from the settings, read once).
@lru_cache(maxsize=1)
def _not_a_count_re() -> re.Pattern[str]:
    format_words = words_re(_check_settings().check_format_words)
    after = rf"(?![\s-]+{format_words.pattern})" if format_words is not None else ""
    return re.compile(rf"\b(?:thousands?{after}|millions?|billions?|hundreds?|fte|full[\s-]+time\s+equivalents?)\b",
                      re.IGNORECASE)


@lru_cache(maxsize=1)
def _check_settings() -> "AnsweringSettings":
    """The package defaults of settings.toml for the words the checks read (a local file never changes them)."""
    from genai_skopje.answering.config import load_answering_settings  # not at the top: config does not import here
    return load_answering_settings()
# A count of a change or difference, or of more, fewer or less, read in the question only; "different" and
# "differently" are no such words.
_CHANGE_RE = re.compile(r"\bchang(?:e|es|ed|ing)\b|\bdifferen(?:ce|ces)\b|\bdiffer(?:s|ed|ing)?\b"
                        r"|\b(?:more|fewer|less)\b", re.IGNORECASE)
# A total another number is part of ("out of 12", "of a total of 12"): no main number of an answer.
_TOTAL_BEFORE_RE = re.compile(r"(?:\bout\s+of|\btotal\s+of)\s*$", re.IGNORECASE)
# Words after "how many" that measure rather than count, and words that make the number an average or a rate.
_MEASURES = frozenset({"hectare", "hectares", "acre", "acres", "square", "cubic", "metre", "metres", "meter", "meters",
                       "kilometre", "kilometres", "kilometer", "kilometers", "km", "mile", "miles", "tonne", "tonnes",
                       "ton", "tons", "kilogram", "kilograms", "kg", "litre", "litres", "liter", "liters", "hour",
                       "hours", "minute", "minutes", "second", "seconds", "day", "days", "week", "weeks", "month",
                       "months", "year", "years", "euro", "euros", "denar", "denars", "dollar", "dollars", "percent",
                       "percentage", "points", "kwh", "mwh", "gwh", "degrees", "times"})
_RATE_RE = re.compile(r"\b(?:per|average|mean|median)\b", re.IGNORECASE)


# "How many days have ...", "how many hours in a week are ...": a unit of time (check_time_units) counted, not a
# duration, when a verb of check_state_verbs follows within a few words; "how many minutes does it take" is a
# duration, so no word of program_parts_do_words may come between (decision of 30.11.2026; words from the settings).
@lru_cache(maxsize=1)
def _time_count_re() -> re.Pattern[str]:
    found = _check_settings()
    units, states, do = (words_re(found.check_time_units, endings=True), words_re(found.check_state_verbs),
                         words_re(found.program_parts_do_words))
    if units is None or states is None:
        return re.compile(r"(?!)")
    between = rf"(?:(?!{do.pattern})\w+\s+){{0,4}}?" if do is not None else r"(?:\w+\s+){0,4}?"
    return re.compile(rf"\bhow\s+many\s+{units.pattern}\s+{between}{states.pattern}", re.IGNORECASE)



_ASKS_YEAR_RE = re.compile(r"\b(?:which|what)\s+year\b|\bwhen\b|\byear\s+did\b", re.IGNORECASE)
# A question that asks for a number: only then is a year of the question, alone, a year given as the value.
_ASKS_NUMBER_RE = re.compile(r"\bhow\s+(?:many|much|long|far|large|big|high|old)\b"
                             r"|\bwhat\s+(?:(?:is|was|are|were)\s+the\s+)?(?:total|number|count|amount|sum|average|mean"
                             r"|median|share|percentage|proportion|value|length|area|size)\b", re.IGNORECASE)
# A yes/no question in its grammar, read by question_values and by the share check (here since package B2, 27.11.2026).
_AUXILIARIES = ("is", "are", "was", "were", "do", "does", "did", "has", "have", "had", "can", "could", "will", "would",
                "should", "shall", "may", "might", "must", "isn't", "aren't", "wasn't", "weren't", "don't", "doesn't",
                "didn't", "hasn't", "haven't")
_YES_NO_RE = re.compile(rf"^\s*(?:{'|'.join(_AUXILIARIES)})\b|\bwhether\b|(?<!\w)дали(?!\w)", re.IGNORECASE)
# A request ("Can you give ...") or a month ("May 2020") is no yes/no question (review 1, 25.11.2026).
_NOT_YES_NO_RE = re.compile(r"^\s*(?:(?:can|could|will|would)\s+you\b|may\s+\d)", re.IGNORECASE)


def is_yes_no(question: str) -> bool:
    """True when `question` is a yes/no question in its grammar: an auxiliary first, "whether" or "дали"; never a
    request such as "Can you give ..." or a month such as "May 2020"."""
    return _YES_NO_RE.search(question) is not None and not _NOT_YES_NO_RE.match(question)


# The rounding a question or Context asks for, in words or digits (package A, decision of 25.11.2026); read here only,
# so that the shared conventions reader stays as it was.
_COUNTS = {"zero": 0, "no": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
_DECIMALS_WORDS_RE = re.compile(
    r"(?:\b(?:to|with|at|in|using|keep(?:ing)?|round\w*|give\w*)\s+|\(\s*)(?:exactly\s+|only\s+)?"
    r"(?P<count>\d|zero|one|two|three|four|five|six)\s+"
    r"(?:decimal(?:\s+places?|s)?\b(?!\s+(?:separator|point|mark|comma|columns?|numbers?))|d\.?\s?p\b\.?)"
    r"|\b(?P<none>no|without)\s+decimal(?:s|\s+places?)?\b"
    r"|\bnearest\s+(?P<nearest>tenth|hundredth|thousandth|whole\s+number|integer)\b"
    r"|\b(?:as|in|to)\s+(?:an?\s+)?(?P<whole>whole\s+numbers?|integers?)\b", re.IGNORECASE)
_NEAREST = {"tenth": 1, "hundredth": 2, "thousandth": 3}


def _decimals_of(match: re.Match[str]) -> int:
    if match["count"]:
        count = match["count"].lower()
        return int(count) if count.isdigit() else _COUNTS[count]
    if match["nearest"]:
        return _NEAREST.get(match["nearest"].lower(), 0)
    return 0


def asked_decimals(text: str) -> int | None:
    """The largest number of decimals a rounding instruction of `text` asks for ("to two decimals", "2 d.p.", "to the
    nearest tenth", "as a whole number", "no decimals"); None when it asks for none."""
    return max((_decimals_of(match) for match in _DECIMALS_WORDS_RE.finditer(text)), default=None)


@lru_cache(maxsize=1)
def _decimal_res() -> tuple[re.Pattern[str], re.Pattern[str], re.Pattern[str]]:
    """The patterns of the lone "Two decimals.", of "whole <unit>" and of "to 1" (the short form), from the words of
    the settings: count words, decimal words, "whole" and its units, "to" and "at" (decision of 30.11.2026)."""
    found = _check_settings()
    count = "|".join([r"\d", *(re.escape(word) for word in found.check_count_words)])
    decimal = words_re(found.check_decimal_words)
    whole, to = words_re(found.check_whole_words), words_re(found.check_to_words)
    units = "|".join(re.escape(unit) for unit in sorted(found.check_whole_units, key=len, reverse=True))
    never = re.compile(r"(?!)")
    # "Two decimals." as a sentence of its own: for every number.
    lone = (re.compile(rf"(?:^|[.!?;]\s*)(?P<count>{count})\s+{decimal.pattern}", re.IGNORECASE)
            if decimal is not None else never)
    # "in whole square metres": zero decimals of that unit; "the whole city" is no instruction.
    whole_unit = (re.compile(rf"{whole.pattern}\s+(?P<unit>{units})(?!\w)", re.IGNORECASE)
                  if whole is not None and units else never)
    # "energy in kWh to 2 decimals, percentages to 1": the decimals left out after an instruction of the sentence.
    short = (re.compile(rf"{to.pattern}\s+(?P<count>{count})\b(?=\s*(?:[.,;)]|$))", re.IGNORECASE)
             if to is not None else never)
    return lone, whole_unit, short


_SENTENCE_BREAK_RE = re.compile(r"[.!?;]\s+")
# A number right before "to": "from 1 to 5" is a range, not the short form of an instruction.
_NUMBER_BEFORE_RE = re.compile(r"\d\s*$")


@dataclass(frozen=True)
class DecimalInstruction:
    """The decimals an instruction of a text asks for and the words it is said about (its scope: "energy in kWh");
    no scope is every number."""
    decimals: int
    scope: str


def _sentence_start(text: str, position: int) -> int:
    return max((match.end() for match in _SENTENCE_BREAK_RE.finditer(text, 0, position)), default=0)


def _count_value(word: str) -> int:
    return int(word) if word.isdigit() else _COUNTS[word.lower()]


def decimal_instructions(text: str) -> list[DecimalInstruction]:
    """Every rounding instruction of `text` in order, each with the words said about it (decision of 30.11.2026):
    "report kW to three decimals" (scope "report kW"), "areas in whole square metres" (zero decimals, scope "areas
    in square metres"), "percentages to 1" after another instruction of its sentence, and "Two decimals." (no scope)."""
    lone, whole_unit, short = _decimal_res()
    found = [(match.start(), match.end(), _decimals_of(match), "") for match in _DECIMALS_WORDS_RE.finditer(text)]
    found += [(match.start("count"), match.end(), _count_value(match["count"]), "")
              for match in lone.finditer(text)
              if not any(start <= match.start("count") < end for start, end, _, _ in found)]
    found += [(match.start(), match.end(), 0, match["unit"]) for match in whole_unit.finditer(text)]
    for match in short.finditer(text):
        begin = _sentence_start(text, match.start())
        if (not any(start <= match.start() < end for start, end, _, _ in found)
                and not _NUMBER_BEFORE_RE.search(text, 0, match.start())
                and any(begin <= end <= match.start() for _, end, _, _ in found)):
            found.append((match.start(), match.end(), _count_value(match["count"]), ""))
    found.sort()
    out, previous = [], 0
    for start, end, decimals, unit in found:
        segment = text[max(previous, _sentence_start(text, start)):start]
        if unit:
            after_and = segment.lower().rfind(" and ")
            segment = f"{segment[max(segment.rfind(',') + 1, after_and + 5 if after_and >= 0 else 0):].strip()} {unit}"
        out.append(DecimalInstruction(decimals, segment.strip(" ,")))
        previous = end
    return out


def _limit_decimals(question: str, context: str, conventions: ContextConventions) -> int | None:
    """The decimals an answer may have: the largest limit of the Context, the conventions and the question (review
    2, 25.11.2026)."""
    found = [limit for limit in (asked_decimals(context), conventions.decimals, asked_decimals(question))
             if limit is not None]
    return max(found, default=None)


@dataclass(frozen=True)
class _Number:
    value: float
    decimals: int
    signed: bool
    percent: bool
    year: bool
    # A total after "out of", or a number in parentheses after another number, such as a conversion.
    secondary: bool = False


def _numbers(text: str) -> list[_Number]:
    out: list[_Number] = []
    starts: list[int] = []
    for match in _NUMBER_RE.finditer(text):
        whole, frac, sign = match["whole"], match["frac"] or "", match["sign"] or ""
        value = float(f"{whole.replace(',', '')}.{frac or '0'}") * (-1.0 if sign in ("-", "−") else 1.0)
        year = not sign and not frac and "," not in whole and _FIRST_YEAR <= value <= _LAST_YEAR
        opened = text.rfind("(", 0, match.start())
        in_brackets = opened > text.rfind(")", 0, match.start()) and any(start < opened for start in starts)
        secondary = in_brackets or _TOTAL_BEFORE_RE.search(text, 0, match.start()) is not None
        out.append(_Number(value, len(frac), bool(sign), bool(match["pct"]), year, secondary))
        starts.append(match.start())
    return out


def asks_count(question: str, context: str, *, number_of: bool = False) -> bool:
    """True when `question` asks how many things there are ("how many <noun>", and "number of" too with `number_of`):
    not a measure (after "number of" too, review 1 of 25.11.2026), an average or a rate, a scale or a unit of the
    Context, or a change."""
    how_many = _HOW_MANY_RE.search(question)
    number = _NUMBER_OF_RE.search(question) if number_of else None
    asked = (any(found is not None and found["noun"].lower() not in _MEASURES for found in (how_many, number))
             or _time_count_re().search(question) is not None)
    return (asked and not _RATE_RE.search(question) and not _not_a_count_re().search(f"{question}\n{context}")
            and not _CHANGE_RE.search(question))


def asks_number(question: str) -> bool:
    """True when `question` asks for a number: "how many/much/long ...", "what is the total/average/area ..."."""
    return _ASKS_NUMBER_RE.search(question) is not None


@dataclass(frozen=True)
class ShareWords:
    """The words of a share asked for, and those of a quantity whose share may pass 0 to 100 %, such as a change, a
    target or a budget (package B2, 27.11.2026); both from the settings."""
    share: tuple[str, ...]
    unbounded: tuple[str, ...]


@lru_cache(maxsize=32)
def words_re(phrases: tuple[str, ...], endings: bool = False) -> re.Pattern[str] | None:
    """Any of `phrases` as whole words in any case, with any spaces between their words; with `endings` a word may end
    in -s, -es, -ed or -ing too ("increased", "rising"). None for no phrase."""
    parts = []
    for phrase in phrases:
        body = r"\s+".join(re.escape(word) for word in phrase.split())
        if endings:
            body = f"{body[:-1]}(?:e|es|ed|ing)?" if phrase.endswith("e") else f"{body}(?:s|es|ed|ing)?"
        parts.append(body)
    return re.compile(rf"(?<!\w)(?:{'|'.join(parts)})(?!\w)", re.IGNORECASE) if parts else None


def _share_value(number: re.Match[str]) -> float:
    """The value of a match of _SHARE_NUMBER_RE, without its sign."""
    return float(f"{number['whole'].replace(',', '')}.{number['frac'] or '0'}")


def _bare_whole_or_none(answer: str, share: re.Pattern[str], asked: Sequence[float]) -> bool:
    """True when the first number after a share word of `answer`, in the same sentence, is a bare 0, 0.0 or 1.0 (no
    sign, no percent; a bare 1 is no share) that is no number of the question or its Context (`asked`)."""
    for word in share.finditer(answer):
        end = _SENTENCE_END_RE.search(answer, word.end())
        number = _SHARE_NUMBER_RE.search(answer, word.end(), len(answer) if end is None else end.start() + 1)
        if number is None or number["sign"] or number["pct"]:
            continue
        value = _share_value(number)
        if (value == 0 or (value == 1 and number["frac"])) and not any(abs(value - found) <= _CLOSE for found in asked):
            return True
    return False


def _whole_or_none(question: str, answer: str, question_numbers: Sequence[tuple[float, int, bool]],
                   words: ShareWords) -> bool:
    """True when `question` asks for a share of a whole and is no yes/no question, and every percentage of the answer,
    but those the question or its Context gives, is exactly 100 or 0; or, with no such percentage, a bare 0, 0.0 or
    1.0 comes right after a share word (the approach after review 3 of package B2, decision of 27.11.2026)."""
    share, unbounded = words_re(words.share), words_re(words.unbounded, endings=True)
    if share is None or not share.search(question) or is_yes_no(question):
        return False
    if unbounded is not None and unbounded.search(question):
        return False
    given = [value for value, _, percent in question_numbers if percent]
    percents = [value for value in (_share_value(match) for match in _SHARE_NUMBER_RE.finditer(answer) if match["pct"])
                if not any(abs(value - other) <= _CLOSE for other in given)]
    if percents:
        return all(value <= _CLOSE or abs(value - 100) <= _CLOSE for value in percents)
    return _bare_whole_or_none(answer, share, [value for value, _, _ in question_numbers])


def _soft_problems(question: str, context: str, answer: str, conventions: ContextConventions,
                   question_numbers: Sequence[tuple[float, int, bool]], expected: str = "",
                   question_types: bool = True, share_words: ShareWords | None = None) -> list[str]:
    numbers = _numbers(answer)
    asked = [value for value, _, _ in question_numbers]

    def in_question(number: _Number) -> bool:
        return any(abs(number.value - value) <= _CLOSE for value in asked)

    values = [n for n in numbers if not n.year and not in_question(n)]
    codes: list[str] = []
    limit = _limit_decimals(question, context, conventions)
    # Only the main number of the answer: the first that is no year, no number of the question and no secondary one.
    main_value = next((n for n in values if not n.secondary), None)
    if limit is not None and main_value is not None and main_value.decimals > limit:
        codes.append(DECIMALS_EXCEEDED)
    if (_SIGN_ASKED_RE.search(f"{question}\n{context}") and any(n.value != 0 for n in values)
            and not any(n.signed and n.value != 0 for n in numbers) and not _DIRECTION_RE.search(answer)):
        codes.append(MISSING_SIGN)
    if (_SHARE_RE.search(question) and not _SHARE_UNBOUNDED_RE.search(question)
            and any(n.percent and not 0 <= n.value <= 100 for n in numbers)):
        codes.append(SHARE_OUT_OF_RANGE)
    # A count or a percentage is guessed from the question text: without `question_types` it is a hint only.
    if question_types and (asks_count(question, context) or expected == EXPECTED_COUNT):
        main = next((n for n in values if not n.percent), None)
        # "1.234" may be a thousands separator: a count with three decimals is taken as whole.
        if main is not None and (main.value < 0 or (main.value != int(main.value) and main.decimals != 3)):
            codes.append(COUNT_NOT_INTEGER)
    if (len(numbers) == 1 and numbers[0].year and in_question(numbers[0])
            and _ASKS_NUMBER_RE.search(question) and not _ASKS_YEAR_RE.search(question)):
        codes.append(YEAR_AS_VALUE)
    # Any number but a year is a percentage given, one equal to a number of the question too (review 1, 25.11.2026).
    if question_types and expected == EXPECTED_PERCENTAGE and all(n.year for n in numbers):
        codes.append(TYPE_MISMATCH)
    if share_words is not None and _whole_or_none(question, answer, question_numbers, share_words):
        codes.append(SHARE_WHOLE_OR_NONE)
    return codes


def _is_sql(answer: str) -> bool:
    if _WITH_RE.search(answer):
        return True
    for match in _SELECT_RE.finditer(answer):
        cols = match["cols"].strip()
        if match["distinct"] or _SQL_COLUMNS_RE.search(cols):
            return True
        # Plain column names count only when SELECT starts a line or a SQL clause follows the table.
        line_start = answer.rfind("\n", 0, match.start()) + 1
        at_start = not answer[line_start:match.start()].strip(" \t\"'`")
        if _IDENTIFIERS_RE.fullmatch(cols) and (at_start or _SQL_CLAUSE_RE.match(match["rest"])):
            return True
    return False


def answer_problems(question: str, context: str, answer: str, conventions: ContextConventions,
                    question_numbers: Sequence[tuple[float, int, bool]], soft: bool,
                    expected: str = "", question_types: bool = True,
                    share_words: ShareWords | None = None) -> tuple[str, ...]:
    """The codes of what is wrong with `answer` to `question`, hard ones first; () when nothing is. `question_numbers`
    are the (value, decimals, percent) of the numbers of the question and its Context; `soft` adds the soft checks;
    `expected` is the kind of answer the question expects (package B, 25.11.2026), "" when it is not known; without
    `question_types` the checks guessed from the question text, count_not_integer and type_mismatch, find nothing (the
    owner's choice of 25.11.2026); `share_words` marks a share of exactly 100 % or 0 %, None leaves that out (package
    B2, 27.11.2026)."""
    if not any(ch.isalnum() for ch in answer):
        return (EMPTY,)
    codes: list[str] = []
    if _is_sql(answer):
        codes.append(SQL_TEXT)
    if soft:
        codes += _soft_problems(question, context, answer, conventions, question_numbers, expected, question_types,
                                share_words)
    return tuple(codes)


_REASONS = {
    EMPTY: "the answer is empty",
    SQL_TEXT: "the answer is SQL code instead of the result in plain words",
    MISSING_SIGN: "the question or its Context asks for the sign, but no number has a + or - sign and no word gives "
                  "the direction",
    SHARE_OUT_OF_RANGE: "a share in percent is below 0 % or above 100 %",
    COUNT_NOT_INTEGER: "the question asks how many, but the count is negative or not a whole number",
    YEAR_AS_VALUE: "the only number is a year from the question, not the value asked for",
    TYPE_MISMATCH: "the question asks for a percentage, but the answer has no number",
    NUMBER_NOT_FROM_SQL: "the main number of the answer is in no SQL result: compute this number in SQL and quote it",
    SHARE_WHOLE_OR_NONE: "the share came out as exactly 100 % or 0 %: the condition may be in both the numerator and "
                         "the denominator, or the division may be integer division, so keep the condition only in the "
                         "numerator and multiply by 100.0, and if the share really is 100 % or 0 %, give it again and "
                         "say why",
}


def problem_reasons(codes: Sequence[str], conventions: ContextConventions, question: str = "",
                    context: str = "", *, sql_rows: int = 0) -> str:
    """The exact reason of each code, once each in their order, for the model's repair; `sql_rows` are the rows of the
    last SQL result with data."""
    def reason(code: str) -> str:
        if code == DECIMALS_EXCEEDED:
            limit = _limit_decimals(question, context, conventions)
            return f"a number has more decimals than the {limit} the Context asks for"
        if code == GAVE_UP_WITH_ROWS:
            return f"SQL returned {sql_rows} rows; answer from them or say which part is missing"
        return _REASONS[code]

    return "; ".join(reason(code) for code in dict.fromkeys(codes))


def number_not_from_sql(answer: str, question_numbers: Sequence[tuple[float, int, bool]],
                        sql_numbers: Sequence[tuple[float, int, bool]], sql_rows: int) -> bool:
    """True when SQL returned `sql_rows` rows (above 0) and the main number of `answer`, the first that is no year, no
    number of the question or its Context (`question_numbers`) and no secondary one, is in no SQL result
    (`sql_numbers`): not as given, not rounded to the decimals it shows, not as a ratio times 100, and not with three
    decimals as a number with dot thousands (package B, 25.11.2026)."""
    if sql_rows <= 0:
        return False
    asked = [value for value, _, _ in question_numbers]
    main = next((n for n in _numbers(answer) if not n.year and not n.secondary
                 and not any(abs(n.value - value) <= _CLOSE for value in asked)), None)
    if main is None:
        return False
    tolerance = 0.5 * 10.0 ** -main.decimals + _CLOSE
    shown = [abs(main.value)] + ([abs(main.value) * 1000] if main.decimals == 3 else [])
    return not any(abs(abs(found) * scale - value) <= tolerance
                   for found, _, _ in sql_numbers for scale in (1, 100) for value in shown)


def gave_up_with_rows(answer: str, phrases: Sequence[str], question_numbers: Sequence[tuple[float, int, bool]],
                      sql_rows: int, *, yes_no: bool = False) -> bool:
    """True when SQL returned `sql_rows` rows (above 0) and `answer` gives up: it holds one of `phrases` as whole words,
    in any case, and no number of its own, a year or a number of the question or its Context aside (package B,
    25.11.2026). An answer to a yes/no question (`yes_no`), or one that starts with Yes, No, Да or Не and a stop, is
    never a give-up (review 1, 25.11.2026)."""
    if sql_rows <= 0 or yes_no or _YES_NO_ANSWER_RE.match(answer):
        return False
    low = answer.lower()
    if not any(re.search(rf"(?<!\w){re.escape(phrase.lower())}(?!\w)", low) for phrase in phrases):
        return False
    asked = [value for value, _, _ in question_numbers]
    return not any(not n.year and not any(abs(n.value - value) <= _CLOSE for value in asked) for n in _numbers(answer))


def is_soft_only(codes: Sequence[str]) -> bool:
    """True when there are problems and none of them is hard."""
    return bool(codes) and not any(code in HARD_CODES for code in codes)


def worse_after_soft_repair(codes: Sequence[str], answer: str, kept_codes: Sequence[str] = ()) -> bool:
    """True when an answer given after a repair for soft problems has a hard problem or no number: the answer before
    the repair is kept. When that answer, with `kept_codes`, only gave up while SQL returned rows (package B), the
    repair needs no number and is worse only when it gives up again."""
    if any(code in HARD_CODES for code in codes):
        return True
    if kept_codes and all(code == GAVE_UP_WITH_ROWS for code in kept_codes):
        return GAVE_UP_WITH_ROWS in codes
    return not _numbers(answer)


_MONTHS = {"january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7, "august": 8,
           "september": 9, "october": 10, "november": 11, "december": 12, "jan": 1, "feb": 2, "mar": 3, "apr": 4,
           "jun": 6, "jul": 7, "aug": 8, "sept": 9, "sep": 9, "oct": 10, "nov": 11, "dec": 12}
_WEEKDAYS = {"monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6,
             "mon": 0, "tues": 1, "tue": 1, "wed": 2, "thurs": 3, "thur": 3, "thu": 3, "fri": 4, "sat": 5, "sun": 6}
_DAY_NAMES = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")


def _alternatives(names: Sequence[str]) -> str:
    return "|".join(sorted(names, key=len, reverse=True))


_WEEKDAY = rf"(?:(?P<weekday>{_alternatives(list(_WEEKDAYS))})\.?,?\s+)?"
_MONTH = rf"(?P<month>{_alternatives(list(_MONTHS))})\b\.?"
_DAY = r"(?P<day>\d{1,2})(?:st|nd|rd|th)?"
_DATE_RES = (
    re.compile(rf"\b{_WEEKDAY}(?:the\s+)?{_DAY}(?:\s+of)?\s+{_MONTH},?\s+(?P<year>\d{{4}})\b", re.IGNORECASE),
    re.compile(rf"\b{_WEEKDAY}{_MONTH}\s+{_DAY},?\s+(?P<year>\d{{4}})\b", re.IGNORECASE),
    # A time may follow an ISO date ("2026-12-12T10:00"); another digit may not.
    re.compile(rf"\b{_WEEKDAY}(?P<year>\d{{4}})-(?P<month>\d{{2}})-(?P<day>\d{{2}})(?!\d)", re.IGNORECASE),
)


def _date_of(match: re.Match[str]) -> date | None:
    month = match["month"].lower()
    try:
        return date(int(match["year"]), _MONTHS[month] if month in _MONTHS else int(month), int(match["day"]))
    except ValueError:
        return None


def full_dates(text: str) -> list[date]:
    """The full dates of `text` written with a month name or in ISO, valid ones only, in order of mention (package E4,
    29.11.2026)."""
    found = sorted((match for pattern in _DATE_RES for match in pattern.finditer(text)), key=lambda m: m.start())
    return [when for match in found if (when := _date_of(match)) is not None]


def date_notes(question: str, context: str, max_lines: int = 12) -> str:
    """The full dates of the question and its Context in exact form, one line each in order of first mention, at most
    `max_lines` of them and then a line with how many more; "" when there is none."""
    text = f"{question}\n{context}"
    found = sorted((match for pattern in _DATE_RES for match in pattern.finditer(text)), key=lambda m: m.start())
    said: dict[date, str] = {}
    for match in found:
        when = _date_of(match)
        if when is None:
            continue
        weekday = (match["weekday"] or "").lower()
        wrong = _DAY_NAMES[_WEEKDAYS[weekday]] if weekday and _WEEKDAYS[weekday] != when.weekday() else ""
        # A wrong weekday named at any mention of the date is kept.
        said[when] = said.get(when) or wrong
    if not said:
        return ""
    lines = [f"- {when.isoformat()} = {when:%Y%m%d}, {_DAY_NAMES[when.weekday()]}"
             + (f" (the text says {wrong})" if wrong else "") for when, wrong in said.items()]
    more = len(lines) - max_lines
    if more > 0:
        lines = [*lines[:max_lines], f"- ({more} more date{'s' if more > 1 else ''} in the text)"]
    return "\n".join(["Dates in exact form:", *lines])
