"""What a question mentions about a period series (line K12, 1.12.2026): periods and ranges of periods, the first or
last record, columns found by the words of their headers and dictionary entries, numbers with comparison words, the
output unit and the file roles. Nothing here knows a title, a label or a file of a particular dataset: everything is
matched against the tables at answer time.

Columns are found by a greedy cover of the question's content words: the column whose header (with its units written as
words) shares the most weight with the words still uncovered is named, its words are covered, and the next one is looked
for. A quantity word ("percent", "change", "average", ...) weighs nothing and can never name a column alone; a
column needs one content word of more than three letters or a unit.
"""

import re
from collections import OrderedDict
from dataclasses import dataclass

from genai_skopje.series.compute import _convertible
from genai_skopje.series.load import Loaded
from genai_skopje.series.table import Table, century_of, period_key

CONTENT_WEIGHT = 1.0
QUANTITY_WEIGHT = 0.0
_WORD = re.compile(r"[A-Za-z]+")
_TIE = 1e-9
_DICTIONARY_WEIGHT = 0.01
_MIN_WORD = 4

# Irregular English verbs, each form to the stem its regular forms reach. Derived words (growth, percentage) are not
# here: they meet their header words by the suffix rule of `stem` and the prefix rule of `related`.
_IRREGULAR = {
    "sold": "sell", "bought": "buy", "brought": "bring", "sent": "send", "left": "leave", "met": "meet",
    "led": "lead", "won": "win", "wrote": "write", "written": "write", "drew": "draw", "drawn": "draw",
    "chose": "choose", "chosen": "choose", "saw": "see", "seen": "see", "knew": "know", "known": "know",
    "thought": "think", "paid": "pay", "lost": "lose", "grew": "grow", "grown": "grow", "rose": "rise",
    "risen": "rise", "fell": "fall", "fallen": "fall", "went": "go", "made": "make", "took": "take", "gave": "give",
    "kept": "keep", "held": "hold", "built": "build", "spent": "spend", "ran": "run", "began": "begin",
}

_STOP = frozenset("""
a an the of in on at to for from by with and or is are was were be been being it its this that these those what which who
whom whose how when where why do does did give gives tell list there than as per each any all me us we i you they them
he she his her their our can could would should will shall may might must has have had not no if then so into about
also just only very more most such other another both either neither between through until till over under again
while during before after above below out up down off than too yet but nor
""".split())

# Words about what is asked of a number, never about which column: they weigh half and cannot name a column alone.
_QUANTITY = frozenset("""
percent percentage change changes changed increase decrease grow growth rise fall drop decline difference gap ratio
share total combined average mean number count value figure record period year label report published publish supply
supplied calculate compare highest largest lowest smallest maximum minimum biggest greatest least most peak top bottom
first last final earliest latest much many exact exactly simply simple independently
""".split())


_SUFFIXES = ("age", "th")  # after "-s", "-es", "-ed" and "-ing" are cut in `stem`: percentage, growth


def stem(word: str) -> str:
    """A simple stem: an irregular form put back, a plural, "-ed" or "-ing" and a final "e" cut."""
    text = word.lower()
    if text in _IRREGULAR:
        return _IRREGULAR[text]
    if len(text) > 4 and text.endswith("ies"):
        return text[:-3] + "y"
    for suffix in ("ing", "ed"):
        if len(text) > 5 and text.endswith(suffix):
            text = text[:-len(suffix)]
            if len(text) > 3 and text[-1] == text[-2] and text[-1] not in "aeiouls":
                text = text[:-1]
            break
    else:
        if len(text) > 3 and text.endswith("es") and (text[-3] in "sxz" or text.endswith(("ches", "shes"))):
            text = text[:-2]
        elif len(text) > 3 and text.endswith("s") and not text.endswith(("ss", "us", "is")):
            text = text[:-1]
    for suffix in _SUFFIXES:
        if len(text) > 5 and text.endswith(suffix):
            text = text[:-len(suffix)]
            break
    if len(text) > 4 and text.endswith("e"):
        text = text[:-1]
    return _IRREGULAR.get(text, text)


MIN_RELATED = 5
_IRREGULAR_ROOTS = frozenset(_IRREGULAR.values())
_VOWELS = frozenset("aeiou")
# English strong-verb ablaut vowel alternations between a verb root and its cognate noun or form (sell/sale,
# sing/song, sit/sat, tell/tale, bind/bond, rise/rose).
_ABLAUT = frozenset({("a", "e"), ("e", "a"), ("i", "o"), ("o", "i"), ("i", "a"), ("a", "i")})
_SINGLE_SYLLABLE = re.compile(r"([^aeiou]+)([aeiou])([^aeiou]+)")


def _root_parts(word: str) -> tuple[str, str, str] | None:
    """The (onset, single vowel, coda) of a monosyllabic stem after dropping a silent trailing 'e' or doubled final
    consonant; None for other shapes."""
    text = word.lower()
    if len(text) >= 4 and text.endswith("e") and text[-2] not in _VOWELS:
        text = text[:-1]
    if len(text) >= 3 and text[-1] == text[-2] and text[-1] not in _VOWELS:
        text = text[:-1]
    match = _SINGLE_SYLLABLE.fullmatch(text)
    return None if match is None or len(text) < 3 else match.groups()


def related(a: str, b: str) -> bool:
    """Two stems that are the same word, one is the start of the other with at least MIN_RELATED letters, or one is an
    irregular verb root and both share a monosyllabic consonant frame with an English ablaut vowel alternation."""
    if a == b:
        return True
    short, long = sorted((a, b), key=len)
    if len(short) >= MIN_RELATED and long.startswith(short):
        return True
    if a in _IRREGULAR_ROOTS or b in _IRREGULAR_ROOTS:
        pa, pb = _root_parts(a), _root_parts(b)
        if pa is not None and pb is not None and pa[0] == pb[0] and pa[2] == pb[2]:
            return pa[1] == pb[1] or (pa[1], pb[1]) in _ABLAUT
    return False


QUANTITY_STEMS = frozenset(stem(word) for word in _QUANTITY)
STOP_STEMS = frozenset(_STOP)


@dataclass(frozen=True)
class ColRef:
    table: str   # table key
    index: int   # Column.index


@dataclass(frozen=True)
class Condition:
    """A comparison with a number: the operator, the number as written, whether a percent sign or the word percent
    followed it, and the column it is about (None when no column could be tied to it)."""
    op: str
    value: float
    percent: bool
    column: ColRef | None
    start: int


@dataclass(frozen=True)
class Mentions:
    periods: tuple[tuple[int, int], ...] = ()                  # period keys in the order of the question
    ranges: tuple[tuple[tuple[int, int], tuple[int, int]], ...] = ()
    positions: tuple[str, ...] = ()                            # "first", "last"
    columns: tuple[ColRef, ...] = ()                           # in the order of their first anchor
    anchors: tuple[tuple[tuple[int, int], ...], ...] = ()      # for each column the (start, end) of its own words
    conditions: tuple[Condition, ...] = ()
    unit_out: str | None = None
    roles: tuple[str, ...] = ()                                # table keys named by their file words, best first
    extremes: tuple[str, ...] = ()                             # "max", "min" cues not used by a column

    def empty(self) -> bool:
        return not (self.periods or self.ranges or self.positions or self.columns
                    or self.conditions or self.roles)


@dataclass(frozen=True)
class _Token:
    stem: str
    start: int
    end: int
    length: int


def tokens(text: str) -> list[_Token]:
    return [_Token(stem(found[0]), found.start(), found.end(), len(found[0])) for found in _WORD.finditer(text)]


# ---------------------------------------------------------------- periods

_PERIOD = re.compile(r"(?<![\d/.])(\d{4}|\d{2})\s*[/–—-]\s*(\d{4}|\d{2})(?![\d/])")
_YEAR = re.compile(r"(?<![\d/.])(\d{4})(?![\d/])")
_RANGE_JOIN = re.compile(r"\s*(?:through|thru|to|until|till|[–—-])\s*", re.IGNORECASE)
_FIRST = frozenset({"first", "earliest", "initial", "opening"})
_LAST = frozenset({"last", "final", "latest", "closing"})
_RECORD_NOUNS = frozenset(stem(word) for word in
                          "record period year row entry observation label".split())


def centuries(tables: tuple[Table, ...]) -> tuple[int, ...]:
    return tuple(dict.fromkeys(century_of(row.label for row in table.rows) for table in tables)) or (2000,)


def row_key(table: Table, label: str) -> tuple[int, int] | None:
    return period_key(label, century_of(row.label for row in table.rows))


def row_of(table: Table, key: tuple[int, int]):
    """The row of a table whose label is the period `key`, in whatever form it is written."""
    century = century_of(row.label for row in table.rows)
    return next((row for row in table.rows if period_key(row.label, century) == key), None)


def _periods(text: str, tables: tuple[Table, ...]):
    known = {row_key(table, row.label) for table in tables for row in table.rows}
    found: list[tuple[int, int, tuple[int, int]]] = []
    for match in _PERIOD.finditer(text):
        options = [period_key(match.group(0), century) for century in centuries(tables)]
        key = next((item for item in options if item in known), None)
        if key is not None:
            found.append((match.start(), match.end(), key))
    taken = [(start, end) for start, end, _ in found]
    for match in _YEAR.finditer(text):  # a plain calendar year, when the tables have rows labelled by years
        key = (int(match.group(1)), int(match.group(1)))
        if key in known and not any(a <= match.start() < b for a, b in taken):
            found.append((match.start(), match.end(), key))
    found.sort()
    ranges = []
    for first, second in zip(found, found[1:]):
        if _RANGE_JOIN.fullmatch(text[first[1]:second[0]]):
            ranges.append((first[2], second[2]))
    periods = tuple(dict.fromkeys(item[2] for item in found))
    return periods, tuple(ranges), [(start, end) for start, end, _ in found]


# ---------------------------------------------------------------- columns

_WORDS_SIZE = 8
# The shape of a unit symbol: an optional SI prefix (m, k, M, G, T) and one to three capitals or a capital and a
# lower-case letter (kVA, kWh, MW, GHz). A header word of this shape names its column as a unit does.
_UNIT_SHAPE = re.compile(r"(?:[mk]|[MGT])?(?:[A-Z]{1,3}|[A-Z][a-z])")


def _unit_shaped(word: str) -> bool:
    return _UNIT_SHAPE.fullmatch(word) is not None

_WORDS: OrderedDict[tuple, dict] = OrderedDict()


def _column_words(loaded: Loaded) -> dict[tuple[str, int], tuple[tuple[tuple[str, int, bool], ...], frozenset[str]]]:
    """For each column the words of its header as (stem, letters, is its unit), and the stems of the text of its
    dictionary entry; kept for the last few sets of tables and entries (by their content, not by identity)."""
    signature = (tuple((table.key, tuple((col.index, col.title, col.unit) for col in table.columns))
                       for table in loaded.tables), tuple((entry.title, entry.text) for entry in loaded.entries))
    kept = _WORDS.get(signature)
    if kept is not None:
        _WORDS.move_to_end(signature)
        return kept
    by_title = {entry.title: entry for entry in loaded.entries}
    found = {}
    for table in loaded.tables:
        for col in table.columns:
            words = []
            for item in _WORD.findall(col.title):
                if stem(item) in STOP_STEMS or len(item) < 2:
                    continue
                words.append((stem(item), len(item), item == col.unit or _unit_shaped(item)))
            entry = by_title.get(col.title)
            extra = frozenset(stem(w) for w in _WORD.findall(entry.text)) if entry else frozenset()
            found[(table.key, col.index)] = (tuple(words), extra)
    _WORDS[signature] = found
    while len(_WORDS) > _WORDS_SIZE:
        _WORDS.popitem(last=False)
    return found


def _weight(word: str) -> float:
    return QUANTITY_WEIGHT if word in QUANTITY_STEMS else CONTENT_WEIGHT


def named_columns(text: str, loaded: Loaded, skip: list[tuple[int, int]]):
    """The columns the words of `text` name, with the spans of the words that name each: (ColRef, spans) in the order
    of the first span. `skip` are spans of the text that are periods."""
    words = _column_words(loaded)
    pending: dict[str, list[tuple[int, int]]] = {}
    for token in tokens(text):
        if token.stem in STOP_STEMS or token.length < 2 or any(a <= token.start < b for a, b in skip):
            continue
        pending.setdefault(token.stem, []).append((token.start, token.end))
    named: list[tuple[ColRef, dict[str, list[tuple[int, int]]]]] = []
    taken: set[tuple[str, int]] = set()
    while pending:
        scored = []
        for (table, index), (header, extra) in words.items():
            if (table, index) in taken:
                continue
            hits = [(key, size, unit) for word, size, unit in header for key in pending if related(key, word)]
            strong = any(_weight(word) == CONTENT_WEIGHT and (size >= _MIN_WORD or unit) for word, size, unit in hits)
            if not strong:
                continue
            score = sum(_weight(word) for word, _, _ in hits)
            score += _DICTIONARY_WEIGHT * len(extra & pending.keys())
            scored.append((score, (table, index), {word for word, _, _ in hits}))
        if not scored:
            break
        best = max(item[0] for item in scored)
        winners = [item for item in scored if best - item[0] <= _TIE]
        covered = set().union(*(item[2] for item in winners))
        for _, key, hit in winners:
            taken.add(key)
            named.append((ColRef(*key), {word: pending[word] for word in hit}))
        for word in covered:
            pending.pop(word, None)
    result = []
    for ref, hit in named:
        others = [other for key, other in named if key != ref]
        own = {word: spans for word, spans in hit.items() if not any(word in o for o in others)} or hit
        spans = sorted(span for group in own.values() for span in group)
        result.append((ref, tuple(spans)))
    result.sort(key=lambda item: item[1][0])
    return result


# ---------------------------------------------------------------- numbers, units, roles

_NUMBER = r"\d[\d,]*(?:\.\d+)?"
COMPARE = re.compile(
    r"\b(?P<cmp>strictly\s+(?:above|greater\s+than|more\s+than|over|higher\s+than|below|under|less\s+than|lower\s+than)"
    r"|above|greater\s+than|more\s+than|exceed(?:s|ing)?|over|higher\s+than"
    r"|at\s+least|not\s+less\s+than|no\s+less\s+than|(?:a\s+)?minimum\s+of"
    r"|below|less\s+than|under|lower\s+than|fewer\s+than"
    r"|at\s+most|not\s+more\s+than|no\s+more\s+than|up\s+to|(?:a\s+)?maximum\s+of)\s+(?:of\s+)?"
    r"(?P<num>" + _NUMBER + r")(?P<pct>\s*(?:%|percent\b|per\s*cent\b))?", re.IGNORECASE)
_UNIT_OUT = re.compile(r"\b(?:in|into|as|to|using)\s+(?P<unit>[A-Za-z][A-Za-z/]*)\b")


def _op(phrase: str) -> str:
    words = " ".join(phrase.lower().split())
    if words.startswith("strictly"):
        return "<" if re.search(r"below|under|less|lower", words) else ">"
    if words.startswith(("at least", "not less", "no less", "a minimum", "minimum")):
        return ">="
    if words.startswith(("at most", "not more", "no more", "up to", "a maximum", "maximum")):
        return "<="
    if words.startswith(("below", "less", "under", "lower", "fewer")):
        return "<"
    return ">"


_NEAR_WORDS = 2


def _conditions(text: str, columns: list[tuple[ColRef, tuple[tuple[int, int], ...]]]) -> tuple[Condition, ...]:
    found = []
    claimed: set[ColRef] = set()
    for match in COMPARE.finditer(text):
        value = float(match["num"].replace(",", "").rstrip("."))
        end = match.end("num") if not match["pct"] else match.end()
        before = [(ref, spans) for ref, spans in columns if spans[-1][1] <= match.start()
                  and match.start() - spans[-1][1] <= 40 and ref not in claimed]
        after = [(ref, spans) for ref, spans in columns if spans[0][0] >= end and spans[0][0] - end <= 12
                 and ref not in claimed]
        near_before = [item for item in before if len(text[item[1][-1][1]:match.start()].split()) <= _NEAR_WORDS]
        near_after = [item for item in after if len(text[end:item[1][0][0]].split()) <= 1]
        pick = None
        if near_before:
            pick = max(near_before, key=lambda item: item[1][-1][1])
        elif near_after and not match["pct"]:
            pick = near_after[0]
        elif before:
            pick = max(before, key=lambda item: item[1][-1][1])
        elif after:
            pick = after[0]
        if pick is not None:
            claimed.add(pick[0])
        found.append(Condition(_op(match["cmp"]), value, bool(match["pct"]), pick[0] if pick else None, match.start()))
    return tuple(found)


def _roles(text: str, tables: tuple[Table, ...]) -> tuple[str, ...]:
    counts: dict[str, int] = {}
    for table in tables:
        for word in table.role_words:
            counts[stem(word)] = counts.get(stem(word), 0) + 1
    asked = {item.stem for item in tokens(text)}
    scored = []
    for table in tables:
        mine = {stem(word) for word in table.role_words if len(word) >= _MIN_WORD and counts[stem(word)] == 1
                and stem(word) not in STOP_STEMS and stem(word) not in QUANTITY_STEMS}
        score = len(mine & asked)
        if score:
            scored.append((-score, table.key))
    return tuple(key for _, key in sorted(scored))


def _extremes(text: str, spans: list[tuple[int, int]]) -> tuple[str, ...]:
    found = []
    spans = [*spans, *(match.span() for match in COMPARE.finditer(text))]
    for token in tokens(text):
        if any(a <= token.start < b for a, b in spans):
            continue
        word = text[token.start:token.end].lower()
        if word in MAX_WORDS:
            found.append("max")
        elif word in MIN_WORDS:
            found.append("min")
    return tuple(dict.fromkeys(found))


MAX_WORDS = frozenset({"highest", "largest", "greatest", "biggest", "maximum"})
MIN_WORDS = frozenset({"lowest", "smallest", "minimum", "least", "fewest"})


def _positions(text: str) -> tuple[str, ...]:
    found = []
    items = tokens(text)
    for number, token in enumerate(items):
        word = text[token.start:token.end].lower()
        kind = "first" if word in _FIRST else "last" if word in _LAST else None
        if kind and any(other.stem in _RECORD_NOUNS for other in items[number + 1:number + 4]):
            found.append(kind)
    return tuple(dict.fromkeys(found))


def _output_unit(text: str, loaded: Loaded) -> str | None:
    """The unit written after "in", "as", "to" ...: a token that is a unit of a column (from its header or the
    dictionary) or has the same base symbol as one with another SI prefix."""
    units = {col.unit for table in loaded.tables for col in table.columns if col.unit and col.unit != "%"}
    for found in _UNIT_OUT.finditer(text):
        token = found["unit"]
        if token in units or any(_convertible(token, unit) for unit in units):
            return token
    return None


def extract(text: str, loaded: Loaded) -> Mentions:
    """What `text` mentions, checked against the tables."""
    tables = loaded.tables
    periods, ranges, spans = _periods(text, tables)
    columns = named_columns(text, loaded, spans)
    used = [span for _, group in columns for span in group]
    return Mentions(
        periods=periods, ranges=ranges, positions=_positions(text),
        columns=tuple(ref for ref, _ in columns), anchors=tuple(group for _, group in columns),
        conditions=_conditions(text, columns), unit_out=_output_unit(text, loaded), roles=_roles(text, tables),
        extremes=_extremes(text, used))


def inherit(own: Mentions, whole: Mentions) -> Mentions:
    """The mentions of a part, with what the part does not name taken from the whole question: periods and ranges,
    columns, conditions, the output unit. A part that names nothing at all has the whole question's."""
    return Mentions(
        periods=own.periods or whole.periods, ranges=own.ranges or (whole.ranges if not own.periods else ()),
        positions=own.positions or (whole.positions if not own.periods else ()),
        columns=own.columns or whole.columns, anchors=own.anchors or whole.anchors,
        conditions=own.conditions or whole.conditions, unit_out=own.unit_out or whole.unit_out,
        roles=own.roles or whole.roles, extremes=own.extremes)
