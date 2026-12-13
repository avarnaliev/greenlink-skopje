"""The conditions a part of a question asks for, found by the program (F03 battery, B1, 30.11.2026, experiment).

From the part, its Context and the guide text, with general English patterns and no model: labels of the codebook
matched whole (a field with one candidate is a pick, a field with several equally good scattered candidates is
`ambiguous`), 0/1 flags named by their column, numeric ranges ("under N", "N or more", "between A and B", "A-B"...),
dates, windows of the day, weekdays. The words and limits are `ExtractSettings`; nothing here knows a name of a
particular data set. A window ends exclusive ("from 7 to 9 am" is 07:00 up to, not including, 09:00).
"""

import re
from dataclasses import dataclass, field, replace
from datetime import date, datetime, time, timedelta
from functools import lru_cache

from genai_skopje.linked.codebook import Codebook, normalize_text
from genai_skopje.linked.codes import canonical_code
from genai_skopje.linked.conditions import Conditions, LabelPick, NumberRange
from genai_skopje.linked.relations import relations
from genai_skopje.linked.dates import DateConvention, DateSettings, Window, month_dates, parse_date, weekdays_from_text
from genai_skopje.linked.table import Table, TableSet
from genai_skopje.linked.terms import TermMatch, TermSettings, content_words, match_terms, norm_words


@dataclass(frozen=True)
class ExtractSettings:
    """English words and limits of the extraction. Word lists are matched whole, case ignored, longest first."""
    below_words: tuple[str, ...] = ("under", "below", "less than", "fewer than", "younger than", "lower than",
                                    "smaller than")
    above_words: tuple[str, ...] = ("over", "above", "more than", "older than", "greater than", "higher than",
                                    "larger than", "exceeding")
    at_least_words: tuple[str, ...] = ("at least", "no less than", "no fewer than", "minimum of", "a minimum of")
    at_most_words: tuple[str, ...] = ("up to and including", "at most", "no more than", "up to", "maximum of",
                                      "a maximum of")
    # After the number: "5 or more".
    at_least_after: tuple[str, ...] = ("or more", "or above", "or over", "or older")
    at_most_after: tuple[str, ...] = ("or less", "or fewer", "or below", "or under", "or younger")
    between_words: tuple[str, ...] = ("between",)
    from_words: tuple[str, ...] = ("from",)
    joiners: tuple[str, ...] = ("to", "until", "through")
    inclusive_words: tuple[str, ...] = ("included", "inclusive", "inclusively", "up to and including")
    exclusive_words: tuple[str, ...] = ("excluded", "exclusive", "exclusively", "not included", "not inclusive")
    # How many characters after a range are read for an inclusive or exclusive word.
    inclusive_reach: int = 20
    # The most words between a number and the column that names it.
    column_words: int = 4
    # Clear phrases that stand for a group of weekdays (Monday is 0); a bare word like "weekday" is no filter.
    weekday_phrases: tuple[tuple[tuple[str, ...], tuple[int, ...]], ...] = (
        (("on weekdays", "on a weekday", "on weekday", "during weekdays", "during the weekdays", "weekdays only",
          "weekday only", "weekdays between", "weekdays from", "weekday between", "weekday from"), (0, 1, 2, 3, 4)),
        (("on weekends", "at weekends", "on the weekend", "at the weekend", "on a weekend", "during weekends",
          "during the weekend", "weekends only", "weekend only", "weekends between", "weekends from",
          "weekend between", "weekend from"), (5, 6)))
    # Words that make a numeric column of a range clear: the column's name must hold the word of the second item.
    column_hints: tuple[tuple[tuple[str, ...], str], ...] = (
        (("aged", "age", "years old", "year-old", "older than", "younger than"), "age"),)
    # The words (singular) a column name may hold for the hint above, besides the hint's own word.
    hint_aliases: tuple[tuple[str, tuple[str, ...]], ...] = (("age", ("years", "yrs", "yr")),)
    # A flag named in the text: "marked as X", "flagged as X", "with X flag", "X flag", "where X is 1".
    mark_words: tuple[str, ...] = ("marked", "flagged", "tagged", "labelled", "labeled", "noted", "coded", "recorded",
                                   "reported", "classified", "identified")
    # Words of a flag column's name that say it is a flag and say nothing of what it flags.
    flag_words: tuple[str, ...] = ("flag", "is", "has", "have", "had", "was", "marked", "indicator")
    # "where X is" followed by one of these.
    truth_words: tuple[str, ...] = ("1", "true", "yes", "set")
    # What stands before a negated label, and the words that end the phrase of a label or of a flag.
    negation_words: tuple[str, ...] = ("other than", "excluding", "excluded", "except", "non", "not")
    phrase_stop_words: tuple[str, ...] = (
        "and", "or", "in", "on", "at", "for", "with", "by", "who", "whom", "which", "that", "where", "when", "from",
        "to", "during", "between", "than", "while", "if", "then", "but", "are", "is", "were", "was", "had", "have",
        "has", "do", "does", "did", "of", "the", "a", "an", "as")
    # The most words read after a marker (a flag phrase, a negated label).
    phrase_words: int = 4
    # "<field> <connector> <value>": the words that stand for "value" and "code".
    value_words: tuple[str, ...] = ("value", "code")
    # Two bounds that are both whole years in this span are a date span, not a numeric range.
    year_min: int = 1900
    year_max: int = 2100
    # The words of a sentence of the guide that define something; only such sentences are read.
    definition_words: tuple[str, ...] = (
        "defined as", "is defined", "are defined", "means", "mean", "is the period", "are the period", "refers to",
        "refer to", "covers", "counts as", "count as", "is considered", "are considered", "is called", "are called",
        "is known as", "are known as", "stands for")
    # Labels that are common words or "no data": picked only when the name of their field is next to them.
    common_labels: tuple[str, ...] = (
        "yes", "no", "other", "others", "unknown", "none", "not known", "not stated", "not specified",
        "not recorded", "not applicable", "unspecified", "missing", "n/a", "na", "not available", "no data",
        "undefined", "not reported")
    # The most words between a label and the name of its field for the name to be "near".
    field_reach: int = 6
    # A numeric column is a coded field (no range) only when more than this share of its distinct values are codes of
    # the codebook: a few codes for "missing" or "out of range" do not make a measurement a code.
    coded_share: float = 0.5
    # A cell share of numbers below which a column is not numeric.
    numeric_share: float = 0.8
    # The guide: a word of the part is a content word of at least this many characters, not in these lists.
    guide_min_word: int = 4
    guide_ignored_words: tuple[str, ...] = (
        "number", "count", "many", "much", "which", "there", "their", "total", "table", "tables", "records",
        "record", "rows", "were", "have", "with", "that", "this", "from", "than", "what", "when", "each", "every",
        "into", "does", "about", "most", "least", "between", "under", "over", "below", "above")
    # Words of a guide sentence that INSTRUCT a computation: read as definitions too.
    instruction_words: tuple[str, ...] = ("sum", "count", "add", "use", "should", "must")
    # Words of a column name that make it a key or a record number: never the column of a range, and the columns a
    # record id or a sub-record number ("<word> N") is looked for in.
    key_words: tuple[str, ...] = ("id", "key", "ref", "index", "no", "num", "number", "idx", "uid")
    # Words that join two weekday names into a range ("Monday to Friday"); a dash does it too.
    weekday_range_words: tuple[str, ...] = ("to", "through", "thru", "until", "till")
    # Words of a column name that make it a key or a reference: never a candidate for a range that names no column.
    range_key_words: tuple[str, ...] = ("id", "key", "ref", "reference", "index", "no", "num", "number", "idx", "uid",
                                        "code")
    # The most candidate columns offered for a range that names no column.
    range_choice_max: int = 3
    # A record id written in the text: at least this many characters, with a digit; at most `max_keys` keys are kept.
    key_min_chars: int = 6
    max_keys: int = 5
    terms: TermSettings = field(default_factory=lambda: TermSettings(max_matches=100, max_per_field=6))
    # The most labels of one field offered as an ambiguous group.
    max_ambiguous: int = 3


_NUM = r"\d+(?:\.\d+)?"
_BEFORE_NUM = r"(?<![\w.:/-])"
_AFTER_NUM = r"(?![\w:/]|\.\d)"
_DASH = "-–—"
_DATE = re.compile(rf"(?<![\w.:/-])\d{{1,4}}[/.-]\d{{1,2}}[/.-]\d{{1,4}}(?![\w:/]|\.\d)", re.ASCII)
_CLOCK = re.compile(r"(?<![\w:])\d{1,2}:\d{2}(?::\d{2})?(?![\w:])", re.ASCII)
_SENTENCE_END = re.compile(r"[.;!?](?:\s|$)")
_WORD = re.compile(r"[a-z0-9]+", re.ASCII)
_CAMEL = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_LETTER_DIGIT = re.compile(r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])")
_LONG_DASH = re.compile(r"\s*[–—]\s*")


def _spaced(text: str) -> str:
    """The text with a space between a letter and a digit (both ways) and "-" around an en or em dash: guides are
    written "size3-7" or "from07:30"."""
    return _LETTER_DIGIT.sub(" ", _LONG_DASH.sub(" - ", text))


@lru_cache(maxsize=256)
def _alt(words: tuple[str, ...]) -> str:
    """A regex alternation of phrases, longest first, blanks as any run of blanks; "" when there are none."""
    ordered = sorted((w.strip().lower() for w in words if w.strip()), key=len, reverse=True)
    return "|".join(r"\s+".join(re.escape(part) for part in w.split()) for w in ordered)


def _with(words: tuple[str, ...], template: str) -> str:
    """The template with its ALT replaced by the alternation of `words`; a pattern that never matches when empty."""
    alternation = _alt(words)
    return template.replace("ALT", alternation) if alternation else r"(?!)"


def _mask(text: str, start: int, end: int) -> str:
    return text[:start] + " " * (end - start) + text[end:]


def _singular(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def _words_of(name: str) -> tuple[str, ...]:
    """The words of a column name, split on blanks, "_" and a case change, singular."""
    return tuple(_singular(w) for w in _WORD.findall(_CAMEL.sub(" ", name).lower()))


def _tokens(text: str) -> list[tuple[str, int, int]]:
    return [(_singular(m.group()), m.start(), m.end()) for m in _WORD.finditer(text)]


def _find_sequence(tokens: list[tuple[str, int, int]], words: tuple[str, ...]) -> list[tuple[int, int]]:
    size = len(words)
    names = [t[0] for t in tokens]
    return [(i, i + size - 1) for i in range(len(names) - size + 1) if tuple(names[i:i + size]) == words]


# ---- columns

def _is_flag(table: Table, name: str) -> bool:
    seen = set(table.canon(name) or ()) - {""}
    return bool(seen) and seen <= {"0", "1"}


def _is_numeric(table: Table, name: str, settings: ExtractSettings) -> bool:
    raw, numbers = table.column(name) or (), table.numbers(name) or ()
    filled = sum(1 for cell in raw if cell)
    parsed = sum(1 for number in numbers if number is not None)
    return filled > 0 and parsed / filled >= settings.numeric_share


def _column_names(ts: TableSet) -> list[str]:
    seen: dict[str, None] = {}
    for table in ts.tables.values():
        for name in table.columns:
            seen.setdefault(name, None)
    return list(seen)


_HYPHENED = re.compile(r"(?<![a-z0-9])[a-z0-9]+(?:-[a-z0-9]+)+(?![a-z0-9])")
_FLAG_SUFFIX = ("flag", "flags", "flagged", "marked", "indicator")


def _hyphened_names(text: str, settings: ExtractSettings) -> set[str]:
    """What a hyphenated word may stand for as a flag name: "x-y-flagged" and "x-ys" are "xy" (hyphens inside words
    removed, a plural "s" removed, a trailing flag word dropped)."""
    ignore = {w.lower() for w in settings.flag_words} | set(_FLAG_SUFFIX)
    found: set[str] = set()
    for match in _HYPHENED.finditer(text.lower()):
        parts = match.group().split("-")
        for end in range(len(parts), 0, -1):
            if end < len(parts) and parts[end] not in ignore:
                break
            joined = "".join(parts[:end])
            found |= {_singular(joined), joined[:-1] if joined.endswith("s") and len(joined) > 2 else joined}
    return found


def _flags(text: str, ts: TableSet, settings: ExtractSettings = ExtractSettings()) -> list[str]:
    tokens = _tokens(text.lower())
    hyphened = _hyphened_names(text, settings)
    ignore = {_singular(w.lower()) for w in settings.flag_words} | set(_FLAG_SUFFIX)
    spoken = {t[0] for t in tokens}
    stops = {_singular(normalize_text(w)) for w in settings.terms.stop_words} | set(settings.phrase_stop_words)
    table_words = {w for table in ts.tables for w in _words_of(table)}
    found: list[str] = []
    for name in _column_names(ts):
        words = _words_of(name)
        if not words or name in found:
            continue
        compact = "".join(w for w in words if w not in ignore)
        # Every content word of the name that is no flag word and no word of a table name is in the text (a
        # hyphenated word counts as its parts), or the whole name is written in order, or in one hyphenated word.
        content = [w for w in words if w not in ignore and w not in table_words and w not in stops]
        if not (content and all(w in spoken for w in content)) and not _find_sequence(tokens, words)                 and not (compact and compact in hyphened):
            continue
        if any(_is_flag(table, name) for table in ts.tables.values() if table.column(name) is not None):
            found.append(name)
    return found


def _phrase_after(lower: str, pos: int, settings: ExtractSettings) -> list[str]:
    """Up to `phrase_words` words that follow `pos`, ended by punctuation or a phrase stop word."""
    stops = set(settings.phrase_stop_words)
    words: list[str] = []
    for match in re.finditer(r"\s*([a-z0-9_]+)|\s*[^\sa-z0-9_]", lower[pos:pos + 120]):
        if not match.group(1) or match.group(1) in stops or len(words) >= settings.phrase_words:
            break
        words.append(match.group(1))
    return words


def _phrase_before(lower: str, pos: int, settings: ExtractSettings) -> list[str]:
    """Up to `phrase_words` words that stand before `pos`, ended by punctuation or a phrase stop word."""
    stops = set(settings.phrase_stop_words)
    words: list[str] = []
    for match in reversed(list(re.finditer(r"([a-z0-9_]+)\s*|[^\sa-z0-9_]\s*", lower[max(0, pos - 120):pos]))):
        if not match.group(1) or match.group(1) in stops or len(words) >= settings.phrase_words:
            break
        words.insert(0, match.group(1))
    return words


def _flag_phrases(text: str, settings: ExtractSettings) -> list[list[str]]:
    """The phrases that name a flag: "marked as X", "with X flag", "X flag", "where X is 1"."""
    lower = text.lower()
    found: list[list[str]] = []
    marks = _alt(settings.mark_words)
    if marks:
        for match in re.finditer(rf"(?<![a-z])(?:{marks})\s+as\s+(?:an?\s+|the\s+)?", lower):
            found.append(_phrase_after(lower, match.end(), settings))
    for match in re.finditer(r"(?<![a-z0-9_])flag(?:s|ged)?(?![a-z0-9_])", lower):
        found.append(_phrase_before(lower, match.start(), settings))
    truth = _alt(settings.truth_words)
    if truth:
        pattern = rf"(?<![a-z])where\s+((?:[a-z0-9_]+\s+){{1,{settings.phrase_words}}}?)is\s+(?:{truth})(?![a-z0-9])"
        for match in re.finditer(pattern, lower):
            found.append(match.group(1).split())
    return found


def _named_flags(text: str, ts: TableSet, settings: ExtractSettings) -> list[str]:
    """The 0/1 columns a flag phrase names: the column whose name words (flag words apart) cover a content word of
    the phrase, the most words first, a name with a flag word next; none when two columns tie."""
    stops = {normalize_text(w) for w in settings.terms.stop_words} | set(settings.phrase_stop_words)
    ignore = {_singular(w.lower()) for w in settings.flag_words}
    columns = [n for n in _column_names(ts)
               if any(_is_flag(t, n) for t in ts.tables.values() if t.column(n) is not None)]
    found: list[str] = []
    for phrase in _flag_phrases(text, settings):
        wanted = {_singular(w) for part in phrase for w in _WORD.findall(part)} - stops - ignore
        scored = []
        for name in columns:
            words = set(_words_of(name))
            rest = words - ignore
            if rest & wanted:
                scored.append(((len(rest & wanted), bool(words & ignore), -len(rest)), name))
        if scored:
            top = max(score for score, _ in scored)
            best = [name for score, name in scored if score == top]
            if len(best) == 1 and best[0] not in found:
                found.append(best[0])
    return found


def _column_for(text: str, start: int, end: int, ts: TableSet, settings: ExtractSettings) -> str:
    """The numeric column named closest to the span [start, end) of `text` within `column_words` words, else ""."""
    tokens = _tokens(text.lower())
    inside = [i for i, t in enumerate(tokens) if t[1] >= start and t[2] <= end]
    first, last = min(inside), max(inside)
    best: list[tuple[int, int, str]] = []
    for order, name in enumerate(_column_names(ts)):
        words = _words_of(name)
        for a, b in _find_sequence(tokens, words) if words else []:
            if b < first:
                gap, side = first - b - 1, 0
            elif a > last:
                gap, side = a - last - 1, 1
            else:
                continue
            if gap <= settings.column_words:
                best.append((gap, side * 1000 + order, name))
    for _, _, name in sorted(best):
        holders = [t for t in ts.tables.values() if t.column(name) is not None]
        if any(not _is_flag(t, name) and _is_numeric(t, name, settings) for t in holders):
            return name
    return ""


def _hinted_column(text: str, start: int, end: int, ts: TableSet, settings: ExtractSettings) -> str:
    """The numeric column a hint word near the span [start, end) points at ("aged", "years old"...): the numeric
    column whose name holds the hint's word, exactly that word first; "" when none or several fit."""
    tokens = _tokens(text.lower())
    inside = [i for i, t in enumerate(tokens) if t[1] >= start and t[2] <= end]
    first, last = min(inside), max(inside)
    for phrases, word in settings.column_hints:
        near = False
        for phrase in phrases:
            words = tuple(_singular(w) for w in _WORD.findall(phrase.lower()))
            for a, b in _find_sequence(tokens, words) if words else []:
                gap = first - b - 1 if b < first else a - last - 1 if a > last else 0
                near = near or gap <= settings.column_words
        if not near:
            continue
        key = _singular(word.lower())
        keys = {key} | {_singular(a.lower()) for k, aliases in settings.hint_aliases if _singular(k.lower()) == key
                        for a in aliases}
        names = [n for n in _column_names(ts) if keys & set(_words_of(n)) and any(
            not _is_flag(t, n) and _is_numeric(t, n, settings) for t in ts.tables.values() if t.column(n) is not None)]
        named = _named_tables(tokens, ts)
        if len(names) > 1:
            # The column of a table the part names first: one column only.
            inside = [n for n in names if any(t in named and ts.tables[t].column(n) is not None for t in ts.tables)]
            names = inside if len(inside) == 1 else names
        exact = [n for n in names if _words_of(n) == (key,)]
        if len(exact) == 1 or (not exact and len(names) == 1):
            return (exact or names)[0]
    return ""


# ---- numbers, dates, windows, weekdays

def _inclusive(text: str, start: int, end: int, settings: ExtractSettings) -> bool | None:
    """True/False when an inclusive/exclusive word is in the span or right after it, else None."""
    tail = text[end:end + settings.inclusive_reach]
    cut = _SENTENCE_END.search(tail)
    region = text[start:end] + (tail[:cut.start()] if cut else tail)
    for words, answer in ((settings.exclusive_words, False), (settings.inclusive_words, True)):
        pattern = _alt(words)
        if pattern and re.search(rf"(?<![a-z])(?:{pattern})(?![a-z])", region):
            return answer
    return None


def _dates(text: str, convention: DateConvention | None) -> tuple[list[date], str]:
    """The dates written in the text and the text with every numeric date blanked."""
    found: list[date] = []
    masked = text
    spots: list[tuple[int, date | None]] = []
    for match in _DATE.finditer(text):
        spots.append((match.start(), parse_date(match.group(), convention)))
        masked = _mask(masked, match.start(), match.end())
    for day, start, end in month_dates(masked):
        spots.append((start, day))
        masked = _mask(masked, start, end)
    for _, parsed in sorted(spots, key=lambda spot: spot[0]):
        if parsed is not None and parsed not in found:
            found.append(parsed)
    return found, masked


def _hour_pattern(n: int, marks: str = "") -> str:
    """One time of a window; `marks` (an alternation of inclusive and exclusive words) lets a word stand after it,
    also inside parentheses: "08:45 exclusive", "08:45 (exclusive)"."""
    mark = rf"(?:\s*\(?\s*(?P<i{n}>{marks})(?![a-z])\s*\)?)?" if marks else ""
    return rf"(?P<h{n}>\d{{1,2}})(?::(?P<m{n}>\d{{2}}))?(?:\s*(?P<p{n}>am|pm)\b)?{mark}"


_TIME_AFTER = r"(?![\d:])"


@lru_cache(maxsize=16)
def _window_patterns(marks: str) -> tuple[re.Pattern, ...]:
    between = rf"(?<![\w:.\-/])between\s+{_hour_pattern(1, marks)}\s+and\s+{_hour_pattern(2, marks)}{_TIME_AFTER}"
    other = (rf"(?<![\w:.\-/])(?:from\s+)?{_hour_pattern(1, marks)}\s*(?:[{_DASH}]|to|until|till)\s*"
             rf"{_hour_pattern(2, marks)}{_TIME_AFTER}")
    return tuple(re.compile(p, re.ASCII | re.IGNORECASE) for p in (between, other))


def _clock_of(hour: int, minute: int, meridiem: str | None) -> time | None:
    if minute > 59:
        return None
    if meridiem is None:
        return time(hour, minute) if hour <= 23 else None
    if not 1 <= hour <= 12:
        return None
    return time(hour % 12 + (12 if meridiem == "pm" else 0), minute)


def _moved(clock: time, minutes: int) -> time:
    return (datetime.combine(date(2000, 1, 1), clock) + timedelta(minutes=minutes)).time()


def _window_of(match: re.Match, said: dict[str, bool] | None = None) -> Window | None:
    """The window of one regex match, or None when it is no time of the day (a plain "5 to 10", a bad hour). A time
    with an inclusive or exclusive word next to it sets that bound: a start is included and an end excluded unless
    the word says otherwise (an excluded start or an included end moves by a minute, the step of a clock)."""
    hours = [int(match["h1"]), int(match["h2"])]
    minutes = [int(match["m1"] or 0), int(match["m2"] or 0)]
    given = [(match["p1"] or "").lower() or None, (match["p2"] or "").lower() or None]
    if not (match["m1"] or match["m2"] or given[0] or given[1]):
        return None
    if given[0] is None and given[1] is not None:
        given[0] = given[1] if hours[0] % 12 <= hours[1] % 12 else ("am" if given[1] == "pm" else "pm")
    elif given[1] is None and given[0] is not None:
        given[1] = given[0] if hours[1] % 12 >= hours[0] % 12 else ("am" if given[0] == "pm" else "pm")
    start, end = (_clock_of(hours[i], minutes[i], given[i]) for i in (0, 1))
    if start is None or end is None or start == end:
        return None
    bounds = [(said or {}).get(" ".join((match.groupdict().get(f"i{n}") or "").lower().split())) for n in (1, 2)]
    if bounds[0] is False:
        start = _moved(start, 1)
    if bounds[1] is True:
        end = _moved(end, 1)
    return Window(start, end)


def _windows(text: str, settings: ExtractSettings = ExtractSettings()) -> tuple[list[Window], str]:
    """The windows of the day in the text and the text with every time blanked."""
    found: list[Window] = []
    masked = text
    said = {" ".join(w.lower().split()): answer for group, answer in ((settings.exclusive_words, False),
                                                                      (settings.inclusive_words, True)) for w in group}
    for pattern in _window_patterns(_alt(tuple(said))):
        for match in pattern.finditer(masked):
            window = _window_of(match, said)
            if match["m1"] or match["m2"] or match["p1"] or match["p2"]:
                masked = _mask(masked, match.start(), match.end())
            if window is not None and window not in found:
                found.append(window)
    for match in list(_CLOCK.finditer(masked)):
        masked = _mask(masked, match.start(), match.end())
    return found, masked


def _weekday_ranges(lower: str, settings: ExtractSettings) -> tuple[set[int], str]:
    """The days of "Monday-Friday", "Mon to Fri", "Monday through Friday" (a range may wrap past Sunday) and the text
    with those ranges blanked."""
    names = {name: number for number, group in enumerate(DateSettings().weekday_names) for name in group}
    day = "|".join(sorted(map(re.escape, names), key=len, reverse=True))
    joiner = "|".join(filter(None, (_alt(settings.weekday_range_words), r"-")))
    found: set[int] = set()
    for match in list(re.finditer(rf"(?<![a-z])({day})\s*(?:{joiner})\s*({day})(?![a-z])", lower)):
        first, last = names[match[1]], names[match[2]]
        found |= {(first + i) % 7 for i in range((last - first) % 7 + 1)}
        lower = _mask(lower, match.start(), match.end())
    return found, lower


def _weekdays(text: str, ts: TableSet, settings: ExtractSettings) -> frozenset[int]:
    found, lower = _weekday_ranges(text.lower(), settings)
    found |= set(weekdays_from_text(lower))
    for phrases, numbers in settings.weekday_phrases:
        pattern = _alt(phrases)
        if pattern and re.search(rf"(?<![a-z])(?:{pattern})(?![a-z])", lower):
            found |= set(numbers)
    return frozenset(found)


def _ranges(text: str, ts: TableSet, settings: ExtractSettings) -> list[NumberRange]:
    """The numeric conditions in `text` (dates and times already blanked by the caller), in the order written."""
    work = text.lower()
    found: list[tuple[int, NumberRange]] = []

    def column(match: re.Match) -> str:
        return (_column_for(text, match.start(), match.end(), ts, settings)
                or _hinted_column(text, match.start(), match.end(), ts, settings))

    def add(match: re.Match, low, high, low_in, high_in) -> None:
        said = _inclusive(work, match.start(), match.end(), settings)
        if said is not None:
            low_in = said if low is not None else low_in
            high_in = said if high is not None else high_in
        if low is not None and high is not None and low > high:
            return
        found.append((match.start(), NumberRange(column(match), low, high, low_in, high_in,
                                                 " ".join(match.group().split()))))

    def scan(pattern: str, handler) -> None:
        nonlocal work
        for match in list(re.finditer(pattern, work)):
            handler(match)
            work = _mask(work, match.start(), match.end())

    number = rf"{_BEFORE_NUM}({_NUM}){_AFTER_NUM}"
    second = rf"({_NUM}){_AFTER_NUM}"
    joiners = "|".join(filter(None, (_alt(settings.joiners), f"[{_DASH}]")))
    low_open = lambda m: add(m, float(m[1]), None, True, False)  # noqa: E731
    scan(_with(settings.at_least_words, rf"(?<![a-z])(?:ALT)\s+{number}"), low_open)
    scan(_with(settings.at_most_words, rf"(?<![a-z])(?:ALT)\s+{number}"),
         lambda m: add(m, None, float(m[1]), True, True))
    both = lambda m: add(m, float(m[1]), float(m[2]), True, True)  # noqa: E731
    scan(_with(settings.between_words, rf"(?<![a-z])(?:ALT)\s+{number}\s+and\s+{second}"), both)
    scan(_with(settings.from_words, rf"(?<![a-z])(?:ALT)\s+{number}\s*(?:{joiners})\s*{second}"), both)
    scan(rf"{number}\s*(?:{joiners})\s*{second}", both)
    scan(_with(settings.at_least_after, rf"{number}\s+(?:ALT)(?![a-z])"), low_open)
    scan(_with(settings.at_most_after, rf"{number}\s+(?:ALT)(?![a-z])"),
         lambda m: add(m, None, float(m[1]), True, True))
    hyphened = rf"(?<![\w.:/])({_NUM}){_AFTER_NUM}"  # a hyphen before the number is allowed: "under-5"
    scan(_with(settings.below_words, rf"(?<![a-z])(?:ALT)[\s-]+{hyphened}"),
         lambda m: add(m, None, float(m[1]), True, False))
    scan(_with(settings.above_words, rf"(?<![a-z])(?:ALT)[\s-]+{hyphened}"),
         lambda m: add(m, float(m[1]), None, False, False))
    return [item for _, item in sorted(found, key=lambda pair: pair[0])]


# ---- labels

def _label_candidates(text: str, codebook: Codebook, ts: TableSet, settings: ExtractSettings) -> dict[str, list[dict]]:
    """Per field the labels of the codebook matched in the text, for fields some table of `ts` has."""
    # Only the words of TABLE names are no distinctive part of a label: a column may be named after what a label says.
    matches: list[TermMatch] = match_terms(text, codebook, list(ts.tables), settings.terms, list(ts.tables))
    by_field: dict[str, dict[str, dict]] = {}
    for match in matches:
        table = ts.table(match.table)
        if table is None or table.column(match.field) is None:
            continue
        label = match.words or norm_words(match.label)
        entry = by_field.setdefault(match.field, {}).setdefault(
            label, {"label": match.label, "norm": label, "kind": match.kind, "score": match.score,
                    "tables": {}, "ref": match.refs[0] if match.refs else None})
        codes = entry["tables"].setdefault(match.table, [])
        if match.code not in codes:
            codes.append(match.code)
    return {name: list(group.values()) for name, group in by_field.items()}


def _spoken(word: str) -> set[str]:
    """A singular word and its other singular form ("-ies" read as "-y"): how a plural meets a table word."""
    return {word, word[:-2] + "y"} if len(word) > 4 and word.endswith("ie") else {word}


def _named_tables(tokens: list[tuple[str, int, int]], ts: TableSet) -> set[str]:
    """The tables the tokens name: the whole name (its words, singular) is written, or every word that tells the table
    from the others (a word not in every table's name; not a number) is: "<word> records", "<word>s"."""
    names = {name: set(_words_of(name)) for name in ts.tables}
    common = set.intersection(*names.values()) if names else set()
    spoken = {w for token in tokens for w in _spoken(token[0])}
    found = set()
    for name, words in names.items():
        distinct = {w for w in words - common if not w.isdigit() and len(w) > 2}
        if (_words_of(name) and _find_sequence(tokens, _words_of(name))) or (distinct and distinct <= spoken):
            found.add(name)
    return found


def _span(tokens: list[tuple[str, int, int]], norm: str) -> tuple[int, int] | None:
    """The token span of a label written whole, or None (a label matched by some of its words has no place)."""
    words = tuple(_singular(w) for w in norm.split())
    whole = _find_sequence(tokens, words) if words else []
    return whole[0] if whole else None


def _gap(a: int, b: int, span: tuple[int, int] | None) -> int:
    return 0 if span is None else max(0, a - span[1] - 1, span[0] - b - 1)


def _name_score(tokens: list[tuple[str, int, int]], field_name: str, span: tuple[int, int] | None, reach: int,
                whole: bool) -> tuple[int, int] | None:
    """How well the name of a field is written within `reach` words of a label: (words of the name missing, words
    between), smaller is better; None when it is not there. `whole` needs every word of the name, in order."""
    words = _words_of(field_name)
    if whole:
        gaps = [_gap(a, b, span) for a, b in (_find_sequence(tokens, words) if words else [])]
        gaps = [g for g in gaps if g <= reach]
        return (0, min(gaps)) if gaps else None
    best: list[int] = []
    for word in set(words):
        gaps = [_gap(i, i, span) for i, t in enumerate(tokens) if t[0] == word]
        gaps = [g for g in gaps if g <= reach]
        if gaps:
            best.append(min(gaps))
    return (len(set(words)) - len(best), min(best)) if best else None


def _is_common(entry: dict, name: str, ts: TableSet, settings: ExtractSettings) -> bool:
    """A common word ("yes", "other"...) or a label the codebook marks as missing in every table it is found in."""
    if entry["norm"] in {normalize_text(w) for w in settings.common_labels}:
        return True
    return all(set(codes) <= set(ts.missing.get((table, name), ())) for table, codes in entry["tables"].items())


Item = tuple[int, str, dict]


def _resolve(items: list[Item], tokens: list[tuple[str, int, int]], named: set[str],
             settings: ExtractSettings) -> tuple[Item | None, list[Item]]:
    """The candidates (position, field, entry) of one label that lives in several fields: the one chosen, else the
    candidates left for a closed choice (at most `max_ambiguous`). The field whose name is near the label wins, then
    the field of a table the part names; never several fields together."""
    scored = [(_name_score(tokens, name, _span(tokens, entry["norm"]), settings.field_reach, False),
               (pos, name, entry)) for pos, name, entry in items]
    hits = [(score, item) for score, item in scored if score is not None]
    pool = items
    if hits:
        top = min(score for score, _ in hits)
        pool = [item for score, item in hits if score == top]
        if len(pool) == 1:
            return pool[0], []
    inside = [item for item in pool if set(item[2]["tables"]) & named]
    if len(inside) == 1:
        return inside[0], []
    return None, sorted(inside or pool, key=lambda item: item[1])[:settings.max_ambiguous]


def _pick(name: str, entry: dict, named: set[str]) -> LabelPick:
    tables = entry["tables"]
    if len(tables) > 1:
        inside = [table for table in tables if table in named]
        if len(inside) == 1:
            tables = {inside[0]: tables[inside[0]]}
    codes: list[str] = []
    for found in tables.values():
        codes += [code for code in found if code not in codes]
    return LabelPick(next(iter(tables)) if len(tables) == 1 else "", name, tuple(codes), entry["label"], entry["ref"])


def _rank(entry: dict, settings: ExtractSettings) -> tuple[int, float]:
    """How well a label covers the text: the most content words, then the better kind, then the fewer words."""
    return (len(content_words(entry["norm"], settings.terms)), entry["score"] - len(entry["norm"].split()) / 50)


def _undominated(entries: list[dict]) -> list[dict]:
    """The labels of one field without those whose words are all inside another matched label of the field (a label
    "other" next to a label "vehicle, other" that holds the same words): the label that holds the words wins."""
    words = [set(e["norm"].split()) for e in entries]
    return [e for i, e in enumerate(entries) if not any(words[i] < words[j] for j in range(len(entries)))]


def _labels(text: str, codebook: Codebook, ts: TableSet, settings: ExtractSettings,
            skip: set[str]) -> tuple[list[LabelPick], list[tuple[LabelPick, ...]], set[str]]:
    """Picks and ambiguous groups of the fields not in `skip`; the fields that gave something. A label that lives
    in several fields goes to ONE field (the one named near it, else the one of the table the part names), else
    to an ambiguous group of (label, field) candidates; a common or no-data label only next to its field's name."""
    normalized = norm_words(text)
    tokens = _tokens(normalized)
    named = _named_tables(tokens, ts)
    found: list[Item] = []
    groups: list[tuple[LabelPick, ...]] = []
    used: set[str] = set()
    for name, entries in _label_candidates(text, codebook, ts, settings).items():
        if name in skip:
            continue
        entries = _undominated(entries)
        whole = [e for e in entries if e["kind"] in ("exact", "phrase")]
        if whole:
            keep = [e for e in whole if not any(o is not e and f" {e['norm']} " in f" {o['norm']} " for o in whole)]
            found += [(normalized.find(entry["norm"]), name, entry) for entry in keep]
        else:
            rank = {id(e): _rank(e, settings) for e in entries}
            top = max(rank.values())
            best = sorted((e for e in entries if rank[id(e)] == top), key=lambda e: e["label"])
            if len(best) == 1:
                found.append((0, name, best[0]))
            else:
                groups.append(tuple(_pick(name, e, named) for e in best[:settings.max_ambiguous]))
                used.add(name)
    by_label: dict[str, list[Item]] = {}
    for item in found:
        by_label.setdefault(item[2]["norm"], []).append(item)
    picks: list[tuple[int, LabelPick]] = []
    for items in by_label.values():
        items = [(pos, name, entry) for pos, name, entry in items
                 if not _is_common(entry, name, ts, settings)
                 or _name_score(tokens, name, _span(tokens, entry["norm"]), settings.field_reach, True) is not None]
        if not items:
            continue
        used.update(name for _, name, _ in items)
        chosen, rest = _resolve(items, tokens, named, settings) if len(items) > 1 else (items[0], [])
        if chosen is not None:
            picks.append((chosen[0], _pick(chosen[1], chosen[2], named)))
        else:
            groups.append(tuple(_pick(name, entry, named) for _, name, entry in rest))
    return [pick for _, pick in sorted(picks, key=lambda pair: pair[0])], groups, used


# ---- an explicit field value, and negated labels

def _connector(settings: ExtractSettings) -> str:
    values = _alt(settings.value_words) or r"(?!)"
    return (rf"(?:\s*(?:==|=|:)\s*|\s+(?:(?:is|of|equals?|equal\s+to|set\s+to)\s+(?:(?:{values})\s+)?"
            rf"|(?:{values})\s+(?:(?:of|is|=)\s+)?))")


def _explicit_values(text: str, ts: TableSet, settings: ExtractSettings,
                     skip: set[str]) -> tuple[list[LabelPick], list[tuple[str, str, str]]]:
    """"<column words> (=|is|of|value|code) <value>" where a table has the column and the value in it, and
    "<column_name> <value>" when the name is written with its underscores: a pick of that code (the codebook's label
    if the table set has one, else the raw value) and the (table, column, code) of every table that has it, for the
    codebook entries of that code. Flags are left to `flags`."""
    lower = text.lower()
    found: list[LabelPick] = []
    refs: list[tuple[str, str, str]] = []
    value = (r"(['\"]?)([a-z0-9_+\-]+(?:\.\d+)?)\1(?![\w/:]|\.\d)"
             rf"(?!\s*(?:[{_DASH}]|to\b|until\b|through\b))")
    for name in _column_names(ts):
        words = _words_of(name)
        holders = [(t, ts.tables[t]) for t in sorted(ts.tables) if ts.tables[t].column(name) is not None]
        if name in skip or not words or all(_is_flag(t, name) for _, t in holders):
            continue
        pattern = (rf"(?<![a-z0-9_]){r'[\s_]+'.join(re.escape(w) + 's?' for w in words)}{_connector(settings)}{value}")
        spelled = rf"(?<![a-z0-9_]){re.escape(name)}\s+{value}" if "_" in name else None
        matches = list(re.finditer(pattern, lower)) + (list(re.finditer(spelled, lower)) if spelled else [])
        for match in matches:
            code = canonical_code(text[match.start(2):match.end(2)])
            having = [t for t, table in holders if code in set(table.canon(name) or ())]
            if not having:
                continue
            named = [t for t in having if t in _named_tables(_tokens(lower), ts)]
            table = having[0] if len(having) == 1 else named[0] if len(named) == 1 else ""
            label = (ts.code_map(having[0], name) or {}).get(code) or text[match.start(2):match.end(2)]
            pick = LabelPick(table, name, (code,), label, None)
            if pick not in found:
                found.append(pick)
            refs += [(t, name, code) for t in having if (t, name, code) not in refs]
    return found, refs


@lru_cache(maxsize=16)
def _marker_pattern(markers: str) -> re.Pattern:
    return re.compile(rf"(?<![a-z0-9])({markers})(?:[\s\-]+|(?=[^a-z0-9\s]))")


def _negations(text: str, codebook: Codebook, ts: TableSet,
               settings: ExtractSettings) -> tuple[str, list[LabelPick]]:
    """The labels `text` excludes ("non-X", "not X", "excluding X", "except X", "other than X") and the text with
    those phrases blanked. A marker that is a word of a label matched whole in the text ("Non fatal", "Not
    known") is part of that label, not a negation; a phrase that holds no label is left as it is."""
    markers = _alt(settings.negation_words)
    if not markers:
        return text, []
    lower = text.lower()
    marker = _marker_pattern(markers)
    if not marker.search(lower):
        return text, []
    whole = [norm_words(p.label) for p in _labels(text, codebook, ts, settings, set())[0]]
    excluded: list[LabelPick] = []
    masked = text
    for match in marker.finditer(lower):
        words = _phrase_after(lower, match.end(), settings)
        if not words or any(f" {normalize_text(match.group(1))} " in f" {norm} " for norm in whole):
            continue
        picks, _, _ = _labels(" ".join(words), codebook, ts, settings, set())
        if picks:
            excluded += [p for p in picks if p not in excluded]
            end = match.end()
            for word in words:
                end = lower.index(word, end) + len(word)
            masked = _mask(masked, match.start(), end)
    return masked, excluded


# ---- the guide

def _guide_sentences(guide: str, part: str, ts: TableSet, settings: ExtractSettings) -> list[str]:
    """The definition sentences of the guide (they hold a definition word) that hold a content word of the part: a
    word that is no stop word and no word of a table or column name."""
    stops = {normalize_text(w) for w in settings.terms.stop_words} | set(settings.guide_ignored_words)
    names = {w for table in ts.tables for w in _words_of(table)} | {w for n in _column_names(ts) for w in _words_of(n)}
    wanted = {_singular(w) for w in _WORD.findall(part.lower())
              if len(w) >= settings.guide_min_word and w not in stops and _singular(w) not in names}
    definition = _alt(settings.definition_words + settings.instruction_words)
    if not wanted or not definition:
        return []
    marker = re.compile(rf"(?<![a-z])(?:{definition})(?![a-z])")
    sentences = re.split(r"(?<=[.!?;])\s+|\n+", guide)
    return [s for s in sentences
            if marker.search(s.lower()) and wanted & {_singular(w) for w in _WORD.findall(s.lower())}]


# ---- a range that names no column, record ids

def _key_column(name: str, settings: ExtractSettings) -> bool:
    return bool(set(_words_of(name)) & {_singular(w.lower()) for w in settings.key_words})


def _hinted(column: str, settings: ExtractSettings) -> bool:
    """Whether the name of a column holds a hint word of the settings or one of its aliases ("age", "years")."""
    aliases = {_singular(k.lower()): a for k, a in settings.hint_aliases}
    hints = {_singular(w.lower()) for _, key in settings.column_hints
             for w in (key, *aliases.get(_singular(key.lower()), ()))}
    return bool(set(_words_of(column)) & hints)


def _is_coded(ts: TableSet, table_name: str, name: str, settings: ExtractSettings) -> bool:
    """A column of codes, not of measurements: most of its distinct values (more than `coded_share`) are codes of its
    CodeMap. A numeric column with a few codes for special values is not coded."""
    codes = ts.code_map(table_name, name)
    if not codes:
        return False
    distinct = set(ts.tables[table_name].canon(name) or ()) - {""}
    return bool(distinct) and len(distinct & set(codes)) / len(distinct) > settings.coded_share


def _range_candidates(item: NumberRange, named: set[str], ts: TableSet,
                      settings: ExtractSettings) -> list[tuple[str, str]]:
    """The (table, column) pairs a range with no column may be about: numeric columns that are no key, no flag and
    no coded field, whose observed values (missing codes left out) reach the bound(s); the tables the part names
    first."""
    found: list[tuple[str, str]] = []
    ways = {column for relation in relations(ts) for way in relation.ways for column in way}
    keywords = {_singular(w.lower()) for w in settings.range_key_words}
    for table_name in sorted(ts.tables, key=lambda t: (t not in named, t)):
        table = ts.tables[table_name]
        for name in table.columns:
            if name in ways or set(_words_of(name)) & keywords or _key_column(name, settings) or _is_flag(table, name) or not _is_numeric(table, name, settings) \
                    or _is_coded(ts, table_name, name, settings):
                continue
            missing = set(ts.missing_codes(table_name, name))
            values = [n for n, code in zip(table.numbers(name) or (), table.canon(name) or ())
                      if n is not None and code not in missing]
            bounds = [b for b in (item.low, item.high) if b is not None]
            if values and bounds and all(min(values) <= b <= max(values) for b in bounds):
                found.append((table_name, name))
    # A column whose name holds a hint word (age, years...) comes first even when the text has none.
    hinted = [c for c in found if _hinted(c[1], settings)]
    return hinted + [c for c in found if c not in hinted]


def _choose_range_columns(ranges: list[NumberRange], sources: list[str], part: str, ts: TableSet,
                          settings: ExtractSettings) -> tuple[list[NumberRange], list[str], list]:
    """For each range of the part with no column: the column when one candidate stands in the table the part names
    (or one in all), else `range_choices`; the table of a column found this way. Returns the ranges, the tables ("" for
    a range left as it was) and the choices, parallel to the ranges."""
    named = _named_tables(_tokens(part.lower()), ts)
    result, tables, choices = [], [], []
    for item, source in zip(ranges, sources):
        found = _range_candidates(item, named, ts, settings) if not item.column and source == "part" else []
        # Columns named like an age come first, and decide alone when the part names no better.
        hinted = [c for c in found if _hinted(c[1], settings)]
        inside = [c for c in (hinted or found) if c[0] in named]
        single = inside[0] if len(inside) == 1 else (hinted or found)[0] if len(hinted or found) == 1 and not inside else None
        if single is not None:
            result.append(replace(item, column=single[1]))
            tables.append(single[0])
            choices.append(())
        else:
            result.append(item)
            tables.append("")
            choices.append(tuple((inside + [c for c in found if c not in inside])[:settings.range_choice_max]))
    return result, tables, choices


def _record_keys(text: str, ts: TableSet, settings: ExtractSettings) -> list[tuple[str, str, str]]:
    """(table, column, value) of the record ids written in `text` (a long token with a digit that is a value of a
    key column) and of a sub-record number written "<word> N", the word one of a key column's name; at most
    `max_keys`. `text` is the text as written."""
    found: list[tuple[str, str, str]] = []

    def add(table_name: str, column: str, value: str) -> None:
        item = (table_name, column, value)
        if item not in found and len(found) < settings.max_keys:
            found.append(item)

    key_columns = [(t, c) for t in sorted(ts.tables) for c in ts.tables[t].columns if _key_column(c, settings)]
    for match in re.finditer(r"(?<![\w.:/-])[A-Za-z0-9][A-Za-z0-9_-]*[A-Za-z0-9](?![\w.:/-])", text):
        token = match.group()
        if len(token) < settings.key_min_chars or not any(ch.isdigit() for ch in token):
            continue
        for table_name, column in key_columns:
            index = ts.tables[table_name].index((column,)) or {}
            value = next((v for v in (token, token.upper(), token.lower()) if (canonical_code(v),) in index), None)
            if value is not None:
                add(table_name, column, canonical_code(value))
    ignored = {_singular(w.lower()) for w in settings.key_words}
    for match in re.finditer(r"(?<![a-z0-9_])([a-z][a-z_]{2,})\s+(\d+)(?![\w.:/]|\.\d)", text.lower()):
        word = _singular(match[1])
        if word in ignored:
            continue
        for table_name, column in key_columns:
            words = _words_of(column)
            if word in words and len(words) > 1 and match[2].lstrip("0") != "" \
                    and canonical_code(match[2]) in set(ts.tables[table_name].canon(column) or ()):
                add(table_name, column, canonical_code(match[2]))
    return found


# ---- all together

@dataclass
class _Found:
    ranges: list[NumberRange] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    flag_tables: list[str] = field(default_factory=list)
    dates: list[date] = field(default_factory=list)
    windows: list[Window] = field(default_factory=list)
    weekdays: frozenset[int] = frozenset()
    spans: list[tuple[int, int]] = field(default_factory=list)


def _flag_tables(text: str, names: list[str], ts: TableSet) -> list[str]:
    """For each flag the one table the text names that holds it, else ""."""
    named = _named_tables(_tokens(text.lower()), ts)
    result = []
    for name in names:
        holders = [t for t in named if ts.tables[t].column(name) is not None and _is_flag(ts.tables[t], name)]
        result.append(holders[0] if len(holders) == 1 else "")
    return result


def _range_tables(text: str, columns: list[str], ts: TableSet) -> list[str]:
    """For each range column the one table the text names that holds it as a number column, else ""."""
    named = _named_tables(_tokens(text.lower()), ts)
    result = []
    for name in columns:
        holders = [t for t in named if name and ts.tables[t].column(name) is not None]
        result.append(holders[0] if len(holders) == 1 else "")
    return result


def _is_year_span(item: NumberRange, settings: ExtractSettings) -> bool:
    bounds = (item.low, item.high)
    return (not item.column and None not in bounds and all(float(b).is_integer() for b in bounds)
            and all(settings.year_min <= b <= settings.year_max for b in bounds))


def _read(text: str, ts: TableSet, convention: DateConvention | None, settings: ExtractSettings,
          with_dates: bool = True, own: bool = True) -> _Found:
    """What `text` holds. `own` is the part itself: only there a range tied to no column stays and two years
    are a span; in the Context and the guide such a range is dropped."""
    dates, masked = _dates(text, convention)
    windows, masked = _windows(masked, settings)
    ranges = _ranges(masked, ts, settings) if text else []
    spans = [r for r in ranges if _is_year_span(r, settings)]
    ranges = [r for r in ranges if r not in spans and (own or r.column)]
    flags = _flags(text, ts, settings) if with_dates else []
    flags += [n for n in _named_flags(text, ts, settings) if n not in flags] if with_dates else []
    return _Found(ranges, flags, _flag_tables(text, flags, ts), dates if with_dates else [], windows,
                  _weekdays(text, ts, settings), [(int(r.low), int(r.high)) for r in spans] if own else [])


def extract_conditions(part: str, context: str, guide: str, codebook: Codebook, ts: TableSet,
                       convention: DateConvention | None,
                       settings: ExtractSettings = ExtractSettings()) -> Conditions:
    """Inputs: the part of the question, its Context, the guide text, the codebook, the tables, the date convention
    (or None) and the settings. Returns the conditions the program finds, every one for ONE column: labels (a label
    of several fields goes to the field named near it, else to the field of the table the part names), `ambiguous`
    groups (candidates, of one field or of several fields, the program could not decide between), flags (a 0/1
    column named whole, `flag_tables` with the table the part names for it), ranges (a range of the Context or the
    guide that no column can be tied to is dropped), `year_spans` (two years written in the part), dates, windows
    and weekdays (clear phrases only). The part comes first; for a kind of condition the part does not give, the
    Context is read, and then, for windows, weekdays and ranges only, the definition sentences of the guide that
    hold a content word of the part (source "guide"). `sources` has one entry per condition in the order labels,
    flags, ranges, dates, windows, one for the weekdays. Never raises on empty text."""
    written = f"{part}\n{context}"
    part_text, part_excludes = _negations(part, codebook, ts, settings)
    picks, groups, fields = _labels(part_text, codebook, ts, settings, set())
    explicit, code_refs = _explicit_values(part, ts, settings, fields)
    picks += explicit
    fields = fields | {p.field for p in picks}
    sources = {"labels": ["part"] * len(picks)}
    context_text, context_excludes = _negations(context, codebook, ts, settings)
    context_picks, context_groups, _ = _labels(context_text, codebook, ts, settings, fields)
    picks += context_picks
    groups += context_groups
    sources["labels"] += ["context"] * len(context_picks)

    own = _read(_spaced(part), ts, convention, settings)
    other = _read(_spaced(context), ts, convention, settings, own=False)
    where: dict[str, list[str]] = {}
    chosen: dict[str, object] = {}
    for kind in ("flags", "ranges", "dates", "windows", "weekdays"):
        for text_source, found in (("part", own), ("context", other)):
            value = getattr(found, kind)
            if value:
                chosen[kind], where[kind] = value, [text_source] * (1 if kind == "weekdays" else len(value))
                if kind == "flags":
                    chosen["flag_tables"] = found.flag_tables
                break
    guided = _Found()
    sentences = _guide_sentences(_spaced(guide), part, ts, settings)
    guide_excludes: list[LabelPick] = []
    for sentence in sentences:
        guide_excludes += [p for p in _negations(sentence, codebook, ts, settings)[1] if p not in guide_excludes]
    for sentence in sentences:
        item = _read(sentence, ts, convention, settings, with_dates=False, own=False)
        guided.ranges += [r for r in item.ranges if r not in guided.ranges]
        guided.windows += [w for w in item.windows if w not in guided.windows]
        guided.weekdays |= item.weekdays
    for kind in ("ranges", "windows", "weekdays"):
        value = getattr(guided, kind)
        if value and kind not in chosen:
            chosen[kind], where[kind] = value, ["guide"] * (1 if kind == "weekdays" else len(value))

    ranges, range_tables, range_choices = _choose_range_columns(
        list(chosen.get("ranges", ())), where.get("ranges", []), part, ts, settings)
    found_tables = _range_tables(part, [r.column for r in ranges], ts)
    range_tables = [t or f for t, f in zip(range_tables, found_tables)]
    return Conditions(
        labels=tuple(picks), flags=tuple(chosen.get("flags", ())), ranges=tuple(ranges),
        dates=tuple(chosen.get("dates", ())), windows=tuple(chosen.get("windows", ())),
        weekdays=frozenset(chosen.get("weekdays", frozenset())), ambiguous=tuple(groups),
        flag_tables=tuple(chosen.get("flag_tables", ())), year_spans=tuple(own.spans),
        excludes=tuple(part_excludes or context_excludes or guide_excludes),
        range_tables=tuple(range_tables), range_choices=tuple(range_choices),
        keys=tuple(_record_keys(written, ts, settings)), code_refs=tuple(code_refs),
        sources=tuple(sources["labels"] + [s for kind in ("flags", "ranges", "dates", "windows", "weekdays")
                                           for s in where.get(kind, [])]))
