"""What one part of a question names (family F02, typed-parts path, experiment): `read_query` fills a `PartQuery` from
the part, the rest of the question and the Context, against the tables and the column glossary of a `TypedContext`.

Rules (all general; the words are in `type_words.toml`):
- dates and date ranges (`D1-D2 Month YYYY`, `D1 to D2 Month YYYY`, `between D1 and D2 Month YYYY`, two full dates joined
  by a dash or "to"): the part first, then the rest of the question and the Context; the end points of a range are not
  single dates. Years alone come the same way and never from inside a date or before a counting noun ("2000 rows").
- numbers: every number of the part outside dates, as written (thousands separators allowed) and as a value.
- columns: a column named exactly (case-insensitive, `_` as a space, whole words; a one-letter name only in quotes), or
  by two words that join to a one-word name ("work flags" for `workflag`, plural allowed).
- measures: the numeric columns named; else the numeric columns whose glossary description shares a content word with
  the part (a plural matches), the column that is the sum of two others first when the part says "total". A word that
  names a table (its stem, or an adjective of a period or sub-key word: hourly, daily) or that is in the descriptions of
  more than a third of the columns selects nothing. For "share of X" X is the numerator (it stays in `columns`) and the
  measure is the total the part speaks of: a named column that is not X, else a described column that is a sum of
  others or whose description says total/overall/all, else the first such column. "share (of ...) classed|counted|
  recorded|listed as W" takes the column W names as X.
- flags: 0/1 columns named, or described by a word of the part (the same words select nothing, nor does a word of four
  letters or more that starts the name of another column: "wind" belongs to `windforce`).
- codes and labels: `<column name or a word of its description> <integer>`; `<start of a one-word column name, at
  least four letters, or the part before a code word> <integer>` when the column holds it ("sky class 3" for
  `skyclass`, "wind level 4" for `windforce`); the value of the sub-key column is a label.
- row_position/row_table: "first"/"last" and, within three words, a word that names a table (its stem, or, for the
  keys, the words of the key columns and of their descriptions when only one table has them), or an adjective of such
  a word before a counting noun ("first hourly record": the table with the sub-key `hour`; "daily": the coarse table).
- holidays: a named fixed-date holiday of the settings next to a year is a date ("Boxing Day 2030").
- extreme: the first max or min word of the part.
- coefficients: `<amount> <unit word>? per <word>` where the word names a numeric column; flat_per_date: an amount
  "for each/per ... date|day"; stated_counts: whole numbers of 100 or more that are no year and no amount.
- decimals: `N decimals`/`N decimal places` (also `six`) in the part, else the rest of the question, else the Context,
  else the default of the limits.
Pure functions, no model; every part is read the same way whatever the data.
"""

import re
import tomllib
from dataclasses import dataclass, field
from datetime import date
from collections import Counter
from functools import cache
from importlib import resources

from genai_skopje.tables.base import column_kind, column_names, normalize_name
from genai_skopje.tables.mentions import _ALIASES, _DMY, _ISO, _MDY, _MONTH
from genai_skopje.tables.typedbase import PartQuery, TypedContext

__all__ = ["read_query", "running_columns", "stem", "subkey_words", "type_words"]

_ORD = r"(?:st|nd|rd|th)?"
_DASH = r"(?:[–—-]|\bto\b|\buntil\b|\bthrough\b)"
_DAY_MONTH = rf"(\d{{1,2}}){_ORD}(?:\s+{_MONTH}\b\.?(?:,?\s+(\d{{4}}))?)?"
_END_DAY = rf"(\d{{1,2}}){_ORD}\s+{_MONTH}\b\.?,?\s+(\d{{4}})(?!\d)"
_RANGE_DMY = re.compile(rf"(?<![\d/-]){_DAY_MONTH}\s*{_DASH}\s*{_END_DAY}", re.IGNORECASE)
_RANGE_BETWEEN = re.compile(rf"\bbetween\s+{_DAY_MONTH}\s+and\s+{_END_DAY}", re.IGNORECASE)
_RANGE_ISO = re.compile(rf"{_ISO.pattern}\s*{_DASH}\s*{_ISO.pattern}", re.IGNORECASE)
_RANGE_ISO_BETWEEN = re.compile(rf"\bbetween\s+{_ISO.pattern}\s+and\s+{_ISO.pattern}", re.IGNORECASE)
_YEAR = re.compile(r"(?<![\d.,/-])(1[5-9]\d{2}|20\d{2}|21\d{2})(?!\d|[.,]\d|[/-]\d)")
_AMOUNT = r"[$€£]?\s?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_NUMBER = re.compile(rf"(?<![\w.])-?(?:\d{{1,3}}(?:,\d{{3}})+|\d+)(?:\.\d+)?")
_COEFFICIENT = re.compile(rf"(?<![\w.])({_AMOUNT})\s*(?:[A-Za-z%]+\s+)?per\s+(?:(?:unit|each|one|every)\s+(?:of\s+)?)*"
                          rf"([A-Za-z_]+)", re.IGNORECASE)
_FLAT = re.compile(rf"(?<![\w.])({_AMOUNT})[^\d.?!;]{{0,40}}?\b(?:for each|for every|on each|per|each|every)\b"
                   rf"[^\d.?!;]{{0,30}}?\b(DATEWORDS)s?\b", re.IGNORECASE)
_DECIMALS = re.compile(r"\b(\w+)\s+decimal(?:\s+places?|s)?\b", re.IGNORECASE)
_WORD = re.compile(r"[^\W\d_]+")
_PAIR = re.compile(r"(?=\b([A-Za-z]+)\s+([A-Za-z]+)\b)")
_LEADING_WORD = re.compile(r"(?<![A-Za-z0-9_])([A-Za-z]{4,})\s+(?:(?:CODEWORDS)(?:e?s)?\s+)?(\d+)(?![\d]|[.,]\d)")
_SHARE = re.compile(r"\b(?:share|proportion|fraction|portion)s?\s+of\s+(?:(?:the|all)\s+)*", re.IGNORECASE)
_CLASSED = re.compile(r"\b(?:share|proportion|percentage|fraction|portion)s?\s+(?:of\s+[^.?!;]{0,60}?\s+)?"
                      r"(?:classed|classified|counted|recorded|listed|labelled|labeled|categori[sz]ed|tagged)\s+as\s+"
                      r"(?:(?:an?|the)\s+)?([A-Za-z_]+)", re.IGNORECASE)
_TOTAL_GLOSS = re.compile(r"\b(?:total|overall|all)\b", re.IGNORECASE)
_CODE_JOIN = r"\s*(?:#|=|:|no\.|number|is|of|equals?|equal to)?\s*(\d+)(?![\d]|[.,]\d)"


@cache
def type_words() -> dict:
    """The parsed `type_words.toml`."""
    return tomllib.loads(resources.files(__package__).joinpath("type_words.toml").read_text(encoding="utf-8"))


def stem(word: str) -> str:
    """A light stem: lower case, a plural "ies" as "y", a plural "s" dropped."""
    word = word.lower()
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


def _stems(words) -> frozenset[str]:
    return frozenset(stem(w) for w in words)


def _blank(text: str, spans: list[tuple[int, int]]) -> str:
    chars = list(text)
    for start, end in spans:
        chars[start:end] = " " * (end - start)
    return "".join(chars)


def _safe_date(year: int, month: int, day: int) -> date | None:
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _month_range(m: re.Match) -> tuple[date, date] | None:
    d1, m1, y1, d2, m2, y2 = m.groups()
    month2, year2 = _ALIASES[m2.lower()], int(y2)
    month1 = _ALIASES[m1.lower()] if m1 else month2
    year1 = int(y1) if y1 else year2
    start, end = _safe_date(year1, month1, int(d1)), _safe_date(year2, month2, int(d2))
    return (start, end) if start and end else None


def _iso_range(m: re.Match) -> tuple[date, date] | None:
    a, b = m.groups()[:3], m.groups()[3:]
    start, end = _safe_date(int(a[0]), int(a[1]), int(a[2])), _safe_date(int(b[0]), int(b[1]), int(b[2]))
    return (start, end) if start and end else None


@cache
def _holiday_patterns() -> tuple[tuple[re.Pattern, int, int], ...]:
    """The patterns of the named holidays of the settings, the longest names first: `<name> <year>`, `<year> <name>`."""
    year = r"(1[5-9]\d{2}|20\d{2}|21\d{2})(?!\d)"
    found = []
    for name, when in sorted(type_words()["query"]["holidays"].items(), key=lambda item: -len(item[0])):
        month, day = (int(part) for part in when.split("-"))
        words = r"\s+".join(re.escape(w).replace("'", "['\u2019]?") for w in name.split())
        after = rf"(?<![A-Za-z]){words}(?![A-Za-z])[\s,]*(?:(?:in|of)\s+)?{year}"
        before = rf"(?<![\d]){year}[\s,]+(?:on\s+)?(?:the\s+)?{words}(?![A-Za-z])"
        found.append((re.compile(f"(?:{after})|(?:{before})", re.IGNORECASE), month, day))
    return tuple(found)


def _scan(text: str) -> tuple[list[tuple[date, date]], list[date], list[tuple[int, int]]]:
    """The ranges and the single dates of a text in order of position, and the spans they take."""
    spans: list[tuple[int, int]] = []
    ranges: list[tuple[int, tuple[date, date]]] = []
    for pattern, read in ((_RANGE_BETWEEN, _month_range), (_RANGE_DMY, _month_range),
                          (_RANGE_ISO_BETWEEN, _iso_range), (_RANGE_ISO, _iso_range)):
        for m in pattern.finditer(_blank(text, spans)):
            found = read(m)
            if found is not None:
                ranges.append((m.start(), tuple(sorted(found))))
                spans.append(m.span())
    singles: list[tuple[int, date]] = []
    rest = _blank(text, spans)
    for pattern, order in ((_ISO, "ymd"), (_DMY, "dmy"), (_MDY, "mdy")):
        for m in pattern.finditer(rest):
            g = m.groups()
            if order == "ymd":
                day = _safe_date(int(g[0]), int(g[1]), int(g[2]))
            elif order == "dmy":
                day = _safe_date(int(g[2]), _ALIASES[g[1].lower()], int(g[0]))
            else:
                day = _safe_date(int(g[2]), _ALIASES[g[0].lower()], int(g[1]))
            if day is not None:
                singles.append((m.start(), day))
                spans.append(m.span())
    for pattern, month, day_of in _holiday_patterns():
        for m in pattern.finditer(_blank(text, spans)):
            singles.append((m.start(), date(int(m.group(1) or m.group(2)), month, day_of)))
            spans.append(m.span())
    return ([r for _, r in sorted(ranges, key=lambda p: p[0])], [d for _, d in sorted(singles, key=lambda p: p[0])],
            spans)


@dataclass
class _Column:
    name: str
    kind: str
    tables: list[str] = field(default_factory=list)
    is_date: bool = False
    is_subkey: bool = False
    is_flag: bool = False
    description: frozenset[str] = frozenset()

    @property
    def numeric(self) -> bool:
        return self.kind in ("int", "float") and not self.is_date and not self.is_subkey


def _description_stems(text: str, generic: frozenset[str]) -> frozenset[str]:
    """The content words of a glossary entry (`doc: text | doc: text`), without the document names."""
    pieces = [piece.partition(": ")[2] or piece for piece in text.split(" | ")]
    return frozenset(s for w in _WORD.findall(" ".join(pieces).lower()) if len(w) >= 4 and w not in generic
                     and (s := stem(w)) not in generic)


def _columns(ctx: TypedContext) -> dict[str, _Column]:
    cached = ctx._cache.get("query_columns")
    if cached is not None:
        return cached
    generic = frozenset(type_words()["query"]["generic_words"])
    found: dict[str, _Column] = {}
    for stem_name in ctx.tables.tables:
        rows, key = ctx.tables.rows(stem_name), ctx.key(stem_name)
        for name in column_names(rows):
            column = found.get(name)
            if column is None:
                column = found[name] = _Column(name, column_kind(rows, name),
                                               description=_description_stems(ctx.glossary.get(name, ""), generic))
            column.tables.append(stem_name)
            column.is_date |= key is not None and name == key.date_column
            column.is_subkey |= key is not None and name == key.subkey_column
    for column in found.values():
        if column.kind == "int" and not column.is_date and not column.is_subkey:
            values = {v for stem_name in column.tables for _, v in ctx.numeric(stem_name, column.name)}
            column.is_flag = bool(values) and values <= {0, 1}
    ctx._cache["query_columns"] = found
    return found


def subkey_words(ctx: TypedContext) -> frozenset[str]:
    """The stems of the words of the sub-key columns' names and descriptions (what the question may call a label)."""
    found: set[str] = set()
    for column in _columns(ctx).values():
        if column.is_subkey:
            found |= _stems(re.split(r"[_\s]+", column.name.lower())) | column.description
    return frozenset(found)


def running_columns(ctx: TypedContext) -> frozenset[str]:
    """The integer columns that count the rows of a table: 1, 2, 3, ... in file order (at least three rows)."""
    cached = ctx._cache.get("query_running")
    if cached is None:
        cached = set()
        for column in _columns(ctx).values():
            if column.kind != "int" or column.is_date or column.is_subkey:
                continue
            for stem_name in column.tables:
                values = [v for _, v in ctx.numeric(stem_name, column.name)]
                if len(values) >= 3 and values == list(range(1, len(values) + 1)):
                    cached.add(column.name)
        ctx._cache["query_running"] = cached = frozenset(cached)
    return cached


def _name_pattern(name: str) -> re.Pattern:
    words = r"[_\s]+".join(re.escape(w) for w in re.split(r"[_\s]+", name.strip()) if w)
    return re.compile(rf"(?<![A-Za-z0-9_]){words}(?![A-Za-z0-9_])", re.IGNORECASE)


def _named_at(text: str, columns: dict[str, _Column]) -> list[tuple[int, str]]:
    found: dict[str, int] = {}
    for name in columns:
        if len(name) < 2:
            hit = re.search(rf"[`'\"]{re.escape(name)}[`'\"]", text, re.IGNORECASE)
        else:
            hit = _name_pattern(name).search(text)
        if hit:
            found[name] = hit.start()
    joined = {stem(name.lower()): name for name in columns if name.isalpha() and len(name) >= 4}
    for m in _PAIR.finditer(text):
        name = joined.get(stem((m.group(1) + m.group(2)).lower()))
        if name is not None and name not in found:
            found[name] = m.start()
    return sorted((at, name) for name, at in found.items())


def _is_sum(ctx: TypedContext, stem_name: str, target: str, others: list[str], share: float) -> bool:
    rows = ctx.tables.rows(stem_name)[:500]
    values = [{c: _num(row.get(c, "")) for c in (*others, target)} for row in rows]
    for i, a in enumerate(others):
        for b in others[i + 1:]:
            usable = [v for v in values if None not in (v[a], v[b], v[target])]
            if usable and sum(abs(v[target] - v[a] - v[b]) < 1e-9 for v in usable) >= share * len(usable):
                return True
    return False


def _num(text: str) -> float | None:
    try:
        return float(text.strip())
    except ValueError:
        return None


def _sum_columns(ctx: TypedContext, names: list[str], columns: dict[str, _Column]) -> set[str]:
    limit = ctx.limits.max_identity_columns
    found: set[str] = set()
    for name in names:
        for stem_name in columns[name].tables:
            others = [c.name for c in columns.values() if c.numeric and not c.is_flag and c.name != name
                      and stem_name in c.tables][:limit]
            if _is_sum(ctx, stem_name, name, others, ctx.limits.identity_min_share):
                found.add(name)
                break
    return found


def _adjectives(word: str) -> set[str]:
    """The adjectives of a period word: hour -> hourly, day -> daily."""
    return {word + "ly", word[:-1] + "ily"} if word.endswith("y") else {word + "ly"}


def _blocked(ctx: TypedContext, columns: dict[str, _Column]) -> frozenset[str]:
    """The words that select no column through the glossary: the words of the table names, the adjectives of the period
    words and of the sub-key columns' names, and the words in the descriptions of more than a third of the columns."""
    cached = ctx._cache.get("query_blocked")
    if cached is None:
        blocked = {stem(w) for name in ctx.tables.tables for w in re.split(r"[_\s]+", name)}
        periods = set(type_words()["query"]["period_words"])
        for column in columns.values():
            if column.is_subkey:
                periods |= {stem(w) for w in re.split(r"[_\s]+", column.name.lower())}
        for word in periods:
            blocked |= _adjectives(word)
        counts = Counter(w for column in columns.values() for w in column.description)
        blocked |= {w for w, n in counts.items() if 3 * n > len(columns)}
        ctx._cache["query_blocked"] = cached = frozenset(blocked)
    return cached


def _starts_of_others(columns: dict[str, _Column], own: _Column, words: frozenset[str]) -> set[str]:
    """The words (four letters or more) that start the name of another column: they belong to that column."""
    return {w for w in words if len(w) >= 4 and any(c is not own and len(c.name) > len(w)
                                                      and c.name.lower().startswith(w) for c in columns.values())}


def _described(columns: dict[str, _Column], pstems: frozenset[str]) -> list[str]:
    scored = [(len(c.description & pstems), i, c.name) for i, c in enumerate(columns.values())
              if c.numeric and not c.is_flag and c.description & pstems]
    return [name for _, _, name in sorted(scored, key=lambda s: (-s[0], s[1]))]


def _sums_first(ctx: TypedContext, candidates: list[str], columns: dict[str, _Column]) -> list[str]:
    sums = _sum_columns(ctx, candidates, columns)
    return [n for n in candidates if n in sums] + [n for n in candidates if n not in sums]


def _measures(ctx: TypedContext, named: list[str], pstems: frozenset[str], columns: dict[str, _Column],
              numerator: str | None = None) -> list[str]:
    chosen = [n for n in named if columns[n].numeric and not columns[n].is_flag and n != numerator]
    if chosen:
        return chosen
    if numerator is not None:
        others = [c.name for c in columns.values() if c.numeric and not c.is_flag and c.name != numerator
                  and set(c.tables) & set(columns[numerator].tables)]
        totals = _sum_columns(ctx, others, columns) | {n for n in others if _TOTAL_GLOSS.search(ctx.glossary.get(n, ""))}
        described = [n for n in _described(columns, pstems - _blocked(ctx, columns)) if n in totals]
        return described[:1] or [n for n in others if n in totals][:1] or [numerator]
    candidates = _described(columns, pstems - _blocked(ctx, columns))
    total = bool(pstems & _stems(type_words()["query"]["total_words"]))
    if not candidates and total:
        candidates = _described(columns, pstems)
    if len(candidates) > 1 and total:
        candidates = _sums_first(ctx, candidates, columns)
    return candidates


def _code_entries(columns: dict[str, _Column]) -> list[tuple[re.Pattern, _Column]]:
    """Patterns `<name or description word> <integer>`: the names of the columns first, then the words of their
    descriptions."""
    entries: list[tuple[re.Pattern, _Column]] = []
    for column in columns.values():
        if len(column.name) >= 2 and not column.is_date:
            words = r"[_\s]+".join(re.escape(w) for w in re.split(r"[_\s]+", column.name) if w)
            entries.append((re.compile(rf"(?<![A-Za-z0-9_]){words}(?![A-Za-z0-9_]){_CODE_JOIN}", re.IGNORECASE),
                            column))
    for column in columns.values():
        if column.is_date:
            continue
        for word in sorted(column.description):
            plural = f"(?:{re.escape(word[:-1])}ies|{re.escape(word)}s?)" if word.endswith("y") else \
                f"{re.escape(word)}(?:e?s)?"
            entries.append((re.compile(rf"(?<![A-Za-z0-9_]){plural}(?![A-Za-z0-9_]){_CODE_JOIN}", re.IGNORECASE),
                            column))
    return entries


def _holds(ctx: TypedContext, column: _Column, value: str) -> bool:
    return any(number == int(value) for stem_name in column.tables for _, number in ctx.numeric(stem_name, column.name))


def _split_entries(columns: dict[str, _Column]) -> list[tuple[re.Pattern, _Column]]:
    """Patterns `<part of a one-word name> <code word> <integer>`: "sky class 3" for the column `skyclass`."""
    entries: list[tuple[re.Pattern, _Column]] = []
    code_words = type_words()["query"]["code_words"]
    for column in columns.values():
        name = column.name.lower()
        if column.is_date or not name.isalpha():
            continue
        for word in code_words:
            if name.endswith(word) and len(name) >= len(word) + 2:
                entries.append((re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name[:-len(word)])}\s+{word}(?:e?s)?"
                                           rf"(?![A-Za-z0-9_]){_CODE_JOIN}", re.IGNORECASE), column))
    return entries


def _leading_matches(text: str, columns: dict[str, _Column]) -> list[tuple[tuple[int, int], str, _Column]]:
    """`<start of a column name, four letters or more> <integer>`: the columns that start with the word."""
    found = []
    pattern = re.compile(_LEADING_WORD.pattern.replace("CODEWORDS", "|".join(type_words()["query"]["code_words"])),
                         re.IGNORECASE)
    for m in pattern.finditer(text):
        word = m.group(1).lower()
        found.extend((m.span(), m.group(2), column) for column in columns.values()
                     if not column.is_date and column.name.isalpha() and len(column.name) > len(word)
                     and column.name.lower().startswith(word))
    return found


def _codes_and_labels(text: str, columns: dict[str, _Column],
                      ctx: TypedContext) -> tuple[list[tuple[str, str]], list[str]]:
    used: list[tuple[int, int]] = []
    codes: list[tuple[str, str]] = []
    labels: list[str] = []

    def record(span: tuple[int, int], value: str, column: _Column) -> None:
        if any(span[0] < end and start < span[1] for start, end in used):
            return
        used.append(span)
        if column.is_subkey:
            if value not in labels:
                labels.append(value)
        elif (column.name, value) not in codes:
            codes.append((column.name, value))

    for pattern, column in _code_entries(columns):
        for m in pattern.finditer(text):
            record(m.span(), m.group(1), column)
    held = [(m.span(), m.group(1), column) for pattern, column in _split_entries(columns)
            for m in pattern.finditer(text)]
    for span, value, column in sorted([*held, *_leading_matches(text, columns)], key=lambda item: item[0]):
        if _holds(ctx, column, value):
            record(span, value, column)
    return codes, labels


def _table_words(ctx: TypedContext, columns: dict[str, _Column]) -> dict[str, str]:
    """A word -> the table it names: the words of a stem, and the words of the key columns and their descriptions that
    only one table has."""
    generic = frozenset(type_words()["query"]["generic_words"]) - {"date", "day"}
    words: dict[str, set[str]] = {}
    for stem_name in ctx.tables.tables:
        for w in re.split(r"[_\s]+", stem_name):
            words.setdefault(stem(w), set()).add(stem_name)
        key = ctx.key(stem_name)
        if key is None:
            continue
        for name in {key.date_column, key.subkey_column} - {None}:
            for w in re.split(r"[_\s]+", name):
                words.setdefault(stem(w), set()).add(stem_name)
            for w in columns[name].description:
                words.setdefault(w, set()).add(stem_name)
    return {w: next(iter(tables)) for w, tables in words.items() if len(tables) == 1 and w not in generic and len(w) > 1}


def _adjective_table(word: str, following: list[str], tables: dict[str, str], ctx: TypedContext) -> str | None:
    """The table an adjective names before a counting noun: hourly -> the table of the word `hour`, daily -> the
    coarse table (one row per date)."""
    cfg = type_words()["query"]
    if not word.endswith("ly") or not following or following[0] not in _stems(cfg["count_nouns"]):
        return None
    base = word[:-3] + "y" if word.endswith("ily") else word[:-2]
    if base in tables:
        return tables[base]
    return ctx.coarse() if base in _stems(cfg["date_words"]) else None


def _row_position(ordered: list[str], tables: dict[str, str], ctx: TypedContext) -> tuple[str | None, str | None]:
    first = _stems(type_words()["query"]["first_words"])
    last = _stems(type_words()["query"]["last_words"])
    for i, word in enumerate(ordered):
        position = "first" if word in first else "last" if word in last else None
        if position is None:
            continue
        for j in range(i + 1, min(i + 4, len(ordered))):
            near = ordered[j]
            if near in tables:
                return position, tables[near]
            table = _adjective_table(near, ordered[j + 1:j + 2], tables, ctx)
            if table is not None:
                return position, table
    return None, None


def _extreme(ordered: list[str]) -> str | None:
    cfg = type_words()["query"]
    top, low = _stems(cfg["max_words"]), _stems(cfg["min_words"])
    for word in ordered:
        if word in top:
            return "max"
        if word in low:
            return "min"
    return None


def _amount(text: str) -> float:
    return float(re.sub(r"[^\d.]", "", text))


def _resolve_word(word: str, columns: dict[str, _Column]) -> str | None:
    """The numeric column a word names: by its whole name, by a word of its name, by a word of its description."""
    target = stem(word)
    numeric = [c for c in columns.values() if c.numeric and not c.is_flag]
    for test in (lambda c: stem(normalize_name(c.name)) == target,
                 lambda c: target in _stems(normalize_name(c.name).split("_")),
                 lambda c: target in c.description):
        for column in numeric:
            if test(column):
                return column.name
    return None


def _coefficients(text: str, columns: dict[str, _Column]) -> tuple[list[tuple[float, str]], list[tuple[int, int]]]:
    found: list[tuple[float, str]] = []
    spans: list[tuple[int, int]] = []
    for m in _COEFFICIENT.finditer(text):
        column = _resolve_word(m.group(2), columns)
        if column is not None:
            found.append((_amount(m.group(1)), column))
            spans.append(m.span(1))
    return found, spans


def _flat(text: str, taken: list[tuple[int, int]]) -> tuple[float | None, list[tuple[int, int]]]:
    words = "|".join(re.escape(w) for w in type_words()["query"]["date_words"])
    pattern = re.compile(_FLAT.pattern.replace("DATEWORDS", words), re.IGNORECASE)
    for m in pattern.finditer(_blank(text, taken)):
        return _amount(m.group(1)), [m.span(1)]
    return None, []


def _numerator(text: str, named_at: list[tuple[int, str]], columns: dict[str, _Column]) -> str | None:
    """X of "share of X": the numeric column named right after the share word."""
    for m in _SHARE.finditer(text):
        for at, name in named_at:
            if m.end() <= at <= m.end() + 30 and columns[name].numeric and not columns[name].is_flag:
                return name
    return None


def _classed_numerator(text: str, columns: dict[str, _Column]) -> str | None:
    """X of "share of <words> classed as X" and "share classed as X": the numeric column the word X names."""
    for m in _CLASSED.finditer(text):
        found = _resolve_word(m.group(1), columns)
        if found is not None:
            return found
    return None


def _decimals(texts: list[str], default: int) -> int:
    numbers = type_words()["query"]["number_words"]
    for text in texts:
        for m in _DECIMALS.finditer(text):
            word = m.group(1).lower()
            if word.isdigit():
                return int(word)
            if word in numbers:
                return numbers[word]
    return default


def _years(text: str, count_nouns: frozenset[str]) -> list[tuple[int, tuple[int, int]]]:
    found = []
    for m in _YEAR.finditer(text):
        following = _WORD.match(text, m.end() + 1) if text[m.end():m.end() + 1] == " " else None
        if following and stem(following.group(0)) in count_nouns:
            continue
        found.append((int(m.group(1)), m.span()))
    return found


def read_query(part: str, question: str, context: str, ctx: TypedContext) -> PartQuery:
    """The `PartQuery` of one part of a question; `question` is the whole question, `context` its Context."""
    cfg = type_words()["query"]
    cap = cfg["max_items"]
    columns = _columns(ctx)
    part_ranges, part_dates, part_spans = _scan(part)
    rest = f"{question}\n{context}"
    rest_ranges, rest_dates, rest_spans = _scan(rest)
    dates = tuple(dict.fromkeys([*part_dates, *rest_dates]))[:cap]
    ranges = tuple(dict.fromkeys([*part_ranges, *rest_ranges]))[:cap]
    text = _blank(part, part_spans)
    count_nouns = _stems(cfg["count_nouns"])
    own_years = _years(text, count_nouns)
    other_years = [y for y, _ in _years(_blank(rest, rest_spans), count_nouns)]
    years = tuple(dict.fromkeys([y for y, _ in own_years] + other_years))[:cap]
    words = [w.lower() for w in _WORD.findall(part)]
    ordered = [stem(w) for w in words]
    pstems = frozenset(ordered)
    coefficients, amount_spans = _coefficients(text, columns)
    flat, flat_spans = _flat(text, amount_spans)
    amount_spans += flat_spans
    year_spans = [span for _, span in own_years]
    numbers, counts = [], []
    for m in _NUMBER.finditer(text):
        raw = m.group(0)
        value = float(raw.replace(",", ""))
        numbers.append((raw, value))
        whole = "." not in raw and value >= 100
        if whole and not any(m.start() < e and s < m.end() for s, e in year_spans + amount_spans):
            counts.append(int(value))
    named_at = _named_at(part, columns)
    named = [name for _, name in named_at]
    numerator = _classed_numerator(part, columns) or _numerator(part, named_at, columns)
    if numerator is not None and numerator not in named:
        named.append(numerator)
    flags = [n for n in named if columns[n].is_flag]
    usable = pstems - _blocked(ctx, columns)
    flags += [c.name for c in columns.values() if c.is_flag and c.name not in flags
              and c.description & (usable - _starts_of_others(columns, c, usable))]
    codes, labels = _codes_and_labels(_blank(text, [span for _, span in own_years]), columns, ctx)
    position, table = _row_position(ordered, _table_words(ctx, columns), ctx)
    return PartQuery(
        text=part, context=context, dates=dates, date_ranges=ranges, years=years, numbers=tuple(numbers[:cap]),
        columns=tuple(named[:cap]), measures=tuple(_measures(ctx, named, pstems, columns, numerator)[:cap]),
        codes=tuple(codes[:cap]), labels=tuple(labels[:cap]), flags=tuple(flags[:cap]), row_position=position,
        row_table=table, extreme=_extreme(ordered), coefficients=tuple(coefficients[:cap]), flat_per_date=flat,
        stated_counts=tuple(counts[:cap]), decimals=_decimals([part, question, context], ctx.limits.default_decimals),
        words=frozenset(words))
