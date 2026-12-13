"""What the program reads from a question for the SQL prompt (package B, 25.11.2026), without any model.

question_values gives one line, "Values in the question: ...", with what the question's own text holds, never guessed:
  dates written day-first or month-first, in ISO: in the order their parts show (a part above 12), else in the one
  order of the source's dates, else in the one order the Context states; else both readings
  numbers with thousands separators or a decimal comma, without them: "1,234,567 = 1234567", "3,5 = 3.5"; a number
  that may be either ("2.862", "12,345") in the one convention the Context states, else both readings
  quoted text exactly as written
  "yes/no question" when the question is one in its grammar: an auxiliary first, "whether" or "дали"
Plain numbers and numbers written as the convention reads them are left out. "" when there is nothing.
"""

import re
from dataclasses import dataclass
from datetime import date
from functools import lru_cache

from genai_skopje.answering.checks import (EXPECTED_COUNT, EXPECTED_PERCENTAGE, asked_decimals, asks_count,
                                           asks_number, full_dates, is_yes_no, words_re)

_LINE = "Values in the question: "
EXPECTED_DECIMAL, EXPECTED_DATE, EXPECTED_YES_NO = "decimal", "date", "yes_no"
EXPECTED_TEXT, EXPECTED_LIST = "text", "list"
_ORDER_NAMES = {"dmy": "day-first", "mdy": "month-first"}
# A date written day-first or month-first, with one separator and a 4-digit year.
_DATE_RE = re.compile(r"(?<![\w./\-])(\d{1,2})([/.\-])(\d{1,2})\2(\d{4})(?![\w]|[./\-]\d)")
# A number with a separator: groups of three, or a decimal point or comma.
_NUMBER_RE = re.compile(r"(?<![\w.,/:\-])(?:\d{1,3}(?:[.,]\d{3})+(?:[.,]\d+)?|\d+[.,]\d+)(?![\w]|[.,/:\-]\d)")
_DMY_RE = re.compile(r"\b(?:dd[/.\-]mm[/.\-]y{2,4}|d/m/y|day[\s-]first|day[\s-]month[\s-]year)\b", re.IGNORECASE)
_MDY_RE = re.compile(r"\b(?:mm[/.\-]dd[/.\-]y{2,4}|m/d/y|month[\s-]first|month[\s-]day[\s-]year)\b", re.IGNORECASE)
_DOT_THOUSANDS_RE = re.compile(r"\b(?:decimal\s+comma|commas?\s+(?:as|for|is)\s+(?:the\s+|a\s+)?decimal"
                               r"|dots?\s+(?:as|for|is)\s+(?:the\s+|a\s+)?thousands?"
                               r"|thousands?\s+(?:separator\s+)?(?:is\s+)?(?:a\s+)?dot)\b", re.IGNORECASE)
_COMMA_THOUSANDS_RE = re.compile(r"\b(?:decimal\s+(?:point|dot)|dots?\s+(?:as|for|is)\s+(?:the\s+|a\s+)?decimal"
                                 r"|commas?\s+(?:as|for|is)\s+(?:the\s+|a\s+)?thousands?"
                                 r"|thousands?\s+(?:separator\s+)?(?:is\s+)?(?:a\s+)?comma)\b", re.IGNORECASE)
_QUOTED_RE = re.compile(r"\"([^\"\n]{1,80})\"|“([^”\n]{1,80})”|„([^“”\n]{1,80})[“”]|«([^»\n]{1,80})»"
                        r"|(?<!\w)'([^'\n]{1,80})'(?!\w)")


def _one(first: str, first_found: bool, second: str, second_found: bool) -> str:
    """`first` or `second` when only that one was found; "" when neither or both were."""
    return "" if first_found == second_found else (first if first_found else second)


def _iso(first: int, second: int, year: int, order: str) -> str | None:
    day, month = (first, second) if order == "dmy" else (second, first)
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return None


def _date_item(match: re.Match[str], source_order: str, context_order: str) -> str | None:
    first, second, year = int(match[1]), int(match[3]), int(match[4])
    if first > 12 or second > 12:
        when = _iso(first, second, year, "dmy" if first > 12 else "mdy")
        return None if when is None else f"{match[0]} = {when}"
    day_first, month_first = _iso(first, second, year, "dmy"), _iso(first, second, year, "mdy")
    if day_first is None or month_first is None:
        return None
    order = source_order or context_order
    if order:
        why = "as the dates of the source" if source_order else "as the Context says"
        return f"{match[0]} = {day_first if order == 'dmy' else month_first} ({_ORDER_NAMES[order]}, {why})"
    return f"{match[0]} = {day_first} (day-first) or {month_first} (month-first)"


def _plain(text: str, thousands: str) -> str:
    decimal = "," if thousands == "." else "."
    return text.replace(thousands, "").replace(decimal, ".")


def _number_item(text: str, thousands: str) -> str | None:
    """`text` without thousands separators and with a decimal point; `thousands` is the separator the Context states
    ("." or ","), or "". None when the number is written as it reads."""
    dots, commas = text.count("."), text.count(",")
    if dots and commas:
        plain = _plain(text, "," if text.rfind(".") > text.rfind(",") else ".")
    elif dots + commas > 1:
        plain = _plain(text, "." if dots else ",")
    else:
        sep = "." if dots else ","
        whole, frac = text.split(sep)
        if len(frac) != 3:
            plain = _plain(text, ".")
        elif thousands:
            plain = _plain(text, thousands)
        elif sep == ".":
            return f"{text} = {whole}{frac} (dot thousands) or {text} (decimal point)"
        else:
            return f"{text} = {whole}{frac} (comma thousands) or {whole}.{frac} (decimal comma)"
    return None if plain == text else f"{text} = {plain}"


def question_values(question: str, context: str = "", date_orders: frozenset[str] = frozenset()) -> str:
    """The line of the values read from `question`; `date_orders` are the orders ("dmy", "mdy") of the source's date
    columns and `context` is read only for its conventions. "" when there is nothing to show."""
    source_order = _one("dmy", "dmy" in date_orders, "mdy", "mdy" in date_orders)
    context_order = _one("dmy", _DMY_RE.search(context) is not None, "mdy", _MDY_RE.search(context) is not None)
    thousands = _one(".", _DOT_THOUSANDS_RE.search(context) is not None,
                     ",", _COMMA_THOUSANDS_RE.search(context) is not None)
    found: list[tuple[int, str]] = []
    dates = list(_DATE_RE.finditer(question))
    found.extend((match.start(), item) for match in dates
                 if (item := _date_item(match, source_order, context_order)) is not None)
    # A number never starts or ends next to a separator and a digit, so no part of a date is read as one.
    for match in _NUMBER_RE.finditer(question):
        if (item := _number_item(match[0], thousands)) is not None:
            found.append((match.start(), item))
    found.extend((match.start(), f'"{next(group for group in match.groups() if group)}"')
                 for match in _QUOTED_RE.finditer(question))
    items = [item for _, item in sorted(found)]
    if is_yes_no(question):
        items.append("yes/no question")
    return f"{_LINE}{'; '.join(items)}" if items else ""


def question_dates(question: str, context: str = "") -> frozenset[date]:
    """Every date `question` and its `context` may mean (package E4, 29.11.2026; the Context too, decision of
    29.11.2026): with a month name, in ISO, or written day-first or month-first; such a date in neither the order its
    parts show nor the one the Context states gives both readings."""
    context_order = _one("dmy", _DMY_RE.search(context) is not None, "mdy", _MDY_RE.search(context) is not None)
    text = f"{question}\n{context}"
    found = set(full_dates(text))
    for match in _DATE_RE.finditer(text):
        first, second, year = int(match[1]), int(match[3]), int(match[4])
        orders = (("dmy" if first > 12 else "mdy",) if first > 12 or second > 12
                  else (context_order,) if context_order else ("dmy", "mdy"))
        found.update(date.fromisoformat(when) for order in orders
                     if (when := _iso(first, second, year, order)) is not None)
    return frozenset(found)


@dataclass(frozen=True)
class Expected:
    """The type of answer a question expects: its kind and the line for the prompt."""
    kind: str
    line: str


_EXPECTED = "Expected answer: "
# A request after a yes/no question ("Give the area."): what it asks for goes with the yes/no (review 1, 25.11.2026).
_REQUEST_RE = re.compile(r"(?:^|[.?!;]\s+)(?:please\s+)?(?:give|state|report|include|list|name|provide|show)\s+"
                         r"(?P<what>[^.?!;]+)", re.IGNORECASE)
_DATE_ASKED_RE = re.compile(r"^\W*when\b|\b(?:what|which)\s+date\b", re.IGNORECASE)
_LIST_RE = re.compile(r"^\W*(?:list|enumerate|name\s+all)\b|^\W*(?:which|what)\s+\w+s\s+(?:are|were|have|had|do|did)\b",
                      re.IGNORECASE)
_NAME_RE = re.compile(r"^\W*(?:which|who|whose)\b|\bwhat\s+(?:is|was)\s+the\s+name\b", re.IGNORECASE)
# A percentage asked for, not a percent in a condition ("above 50%") (review 1, 25.11.2026).
_PERCENT_ASKED_RE = re.compile(r"\b(?:what|which)\s+(?:(?:is|was|are|were)\s+the\s+)?"
                               r"(?:percentage|percent|per\s*cent|share|proportion)\b"
                               r"|\bby\s+what\s+(?:percentage|percent|per\s*cent)\b"
                               r"|\b(?:give|state|report|calculate|compute|find)\s+the\s+"
                               r"(?:percentage|share|proportion)\b"
                               r"|\b(?:in|as)\s+(?:an?\s+)?(?:percent|percentage|per\s*cent)\b|\bin\s+%", re.IGNORECASE)
_SHARE_RE = re.compile(r"\b(?:share|proportion)\b", re.IGNORECASE)


def _decimals(count: int | None) -> str:
    return "" if count is None else f" with {count} decimal{'' if count == 1 else 's'}"


def _typed(question: str, context: str, decimals: int | None) -> Expected | None:
    """The kind of answer `question`, no yes/no question, asks for, and its description without the prefix."""
    if _DATE_ASKED_RE.search(question):
        return Expected(EXPECTED_DATE, "date")
    if _LIST_RE.search(question):
        return Expected(EXPECTED_LIST, "list")
    if _NAME_RE.search(question):
        return Expected(EXPECTED_TEXT, "text/name")
    if asks_count(question, context):
        return Expected(EXPECTED_COUNT, "integer count")
    if _PERCENT_ASKED_RE.search(question) or (_SHARE_RE.search(question) and _PERCENT_ASKED_RE.search(context)):
        return Expected(EXPECTED_PERCENTAGE, f"percentage{_decimals(decimals)}")
    if asks_count(question, context, number_of=True):
        return Expected(EXPECTED_COUNT, "integer count")
    if decimals is not None:
        return Expected(EXPECTED_DECIMAL, f"decimal value{_decimals(decimals)}")
    return None


# Where a second part of a question starts (package B2, the approach after review 3, decision of 27.11.2026): only at
# a question word of the setting after "and", ";", a stop or a comma; after a bare comma never at a relative word, so
# that "which", "who", "whose", "when" or "where" of a relative clause stays in its part. A request ("Give the permit
# count") never starts a part. A first piece of no known shape with no question word at all ("In Centar, how many
# ...") is no part (reviews 4 and 5 of package B2, decisions of 27.11.2026).
_RELATIVE_WORDS = frozenset({"which", "who", "whose", "when", "where"})
# The same words, sorted, for the program's parts (review 1 of phases 2-3).
RELATIVE_WORDS = tuple(sorted(_RELATIVE_WORDS))


@lru_cache(maxsize=32)
def _part_re(words: tuple[str, ...]) -> tuple[re.Pattern[str], re.Pattern[str]] | None:
    """Any of the question words `words`, and where a later part starts by them; None for no word."""
    any_word = words_re(words)
    if any_word is None:
        return None
    pattern = rf"\s*(?:,?\s+and\s+|;\s*|[.?!]\s+)(?={any_word.pattern})"
    after_comma = words_re(tuple(word for word in words if word.lower() not in _RELATIVE_WORDS))
    if after_comma is not None:
        pattern += rf"|\s*,\s*(?={after_comma.pattern})"
    return any_word, re.compile(pattern, re.IGNORECASE)


def clause_splitter(words: tuple[str, ...]) -> re.Pattern[str] | None:
    """Where a later part of a question starts by the question words `words`, as package B2 splits it (the program's
    parts, experiment of 29.11.2026); None for no word."""
    found = _part_re(words)
    return None if found is None else found[1]


def answer_kind(text: str, context: str, decimals: int | None) -> str | None:
    """The kind of answer `text`, no yes/no question, asks for, as package B2 reads a part; None when unknown."""
    found = _part(text, context, decimals)
    return None if found is None else found.kind


def _part(text: str, context: str, decimals: int | None) -> Expected | None:
    """The kind and description of one part; a decimal value only when the part asks for a number, so that a part of
    no known shape is left out."""
    found = _typed(text, context, decimals)
    if found is not None and found.kind == EXPECTED_DECIMAL and not asks_number(text):
        return None
    return found


def _parts_line(question: str, context: str, decimals: int | None, words: tuple[str, ...]) -> str | None:
    """Every part's description in order, when a part of a known shape is followed by at least one more; a part of no
    known shape is left out, and so is a first one with no question word at all. None when the question has no second
    part."""
    found_words = _part_re(words)
    if found_words is None:
        return None
    any_word, split = found_words
    first, *later = [piece for piece in split.split(question) if piece.strip()] or [""]
    head = _part(first, context, decimals)
    if head is None and later and any_word.search(first) is None:
        first, *later = later
        head = _part(first, context, decimals)
    if head is None:
        return None
    lines = [head.line, *(found.line for piece in later if (found := _part(piece, context, decimals)) is not None)]
    return "; ".join(lines) if len(lines) > 1 else None


def expected_answer(question: str, context: str = "", *, parts: bool = False,
                    part_words: tuple[str, ...] = ()) -> Expected | None:
    """The type of answer `question` expects, by its question words first: yes/no (always with the values that
    support it, and what a following request asks for), a date ("when", "what date"), a list or a name ("which",
    "who", "list"), an integer count of "how many" things, a percentage when one is asked for (with the decimals
    asked), an integer count of a "number of" things, else a decimal value when decimals are asked. None when its
    shape is unknown. "Number of" never wins over an asked percentage (review 2, 25.11.2026). With `parts` a question
    of more parts gets the type of each in order on its line (package B2, 27.11.2026), and the kind of the whole
    question, as without parts, "" when that is unknown. A part starts only at a question word of `part_words`, never
    at a request (the approach after review 3 of package B2, decision of 27.11.2026). A first piece of no known shape
    with no question word at all ("In Centar,") is no part, and the parts after it stay; a question word anywhere in
    the first piece, a relative "where", "when", "which" or "whose" included ("For the parks where ..."), keeps the
    type of the whole question, never a false part (reviews 4 and 5 of package B2, decisions of 27.11.2026; a known
    limit kept on purpose, decision of 2026-11-27)."""
    decimals = max((found for found in (asked_decimals(question), asked_decimals(context)) if found is not None),
                   default=None)
    if is_yes_no(question):
        asked = " and ".join(match["what"].strip() for match in _REQUEST_RE.finditer(question))
        plus = f", plus {asked}" if asked else ""
        return Expected(EXPECTED_YES_NO, f"{_EXPECTED}yes/no, with the values that support it{plus}")
    found = _typed(question, context, decimals)
    line = _parts_line(question, context, decimals, part_words) if parts else None
    if line is not None:
        return Expected("" if found is None else found.kind, f"{_EXPECTED}{line}")
    return None if found is None else Expected(found.kind, f"{_EXPECTED}{found.line}")
