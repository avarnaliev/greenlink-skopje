"""Matching the words of a question to the labels of a codebook (F03, 30.11.2026, experiment): which code of which
field does the text talk about. The model picks only among these matches. Nothing here knows a label of a particular
data set; the stop words and the limits are `TermSettings`."""

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache

from genai_skopje.gtfs.facts import Fact, RowRef
from genai_skopje.linked.codebook import Codebook, CodeEntry, normalize_text, table_names

KIND_RANK = {"exact": 3, "phrase": 2, "subset": 1}

_PARENS = re.compile(r"\([^)]*\)?|\[[^\]]*\]?")
_DASH_QUALIFIER = re.compile(r"\s[-\u2013\u2014]\s.*$")


def norm_words(text: str) -> str:
    """`normalize_text` with a "/" read as "or" ("alpha/beta" is "alpha or beta"): how labels and texts are compared."""
    return normalize_text(text.replace("/", " or "))


def core_label(label: str) -> str:
    """The normalised label without its qualifier: words inside parentheses or brackets and after a spaced dash are
    optional for matching ("Kind A (with extra parts)" is "kind a"). A label that is only a qualifier stays whole."""
    core = _DASH_QUALIFIER.sub("", _PARENS.sub(" ", label))
    return norm_words(core) or norm_words(label)


@dataclass(frozen=True)
class TermSettings:
    stop_words: tuple[str, ...] = (
        "a", "an", "the", "of", "in", "on", "at", "to", "for", "and", "or", "is", "are", "was", "were", "be", "by",
        "with", "from", "as", "that", "this", "it", "its", "than", "other", "s")
    # The most matches returned.
    max_matches: int = 20
    # A label shorter than this (after normalising) matches only as the whole text.
    min_label_chars: int = 2
    # The most candidates for one field of one table (skeleton v2: a small sheet per part of the question).
    max_per_field: int = 3
    # A label that starts with one of these matches by its other words only when the text has this word next to them.
    fallback_words: tuple[str, ...] = ("other", "unknown", "not known", "none", "missing", "unclassified")
    # How many words from the fallback word the rest of its label may stand in the text.
    fallback_reach: int = 2


@dataclass(frozen=True)
class TermMatch:
    """A label found in the text. `table` is "" when the codebook entry holds for every table and no tables were
    given; `kind` is "exact", "phrase" or "subset"; `score` is the kind's rank (3, 2, 1) plus a small part for the
    number of words of the label; `refs` are the codebook rows."""
    table: str
    field: str
    code: str
    label: str
    kind: str
    score: float
    refs: tuple[RowRef, ...] = ()
    # The normalised label as it matched: whole, or without its qualifier when only that matched.
    words: str = field(default="", compare=False)


def _sing(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def _name_words(names: Iterable[str]) -> frozenset[str]:
    """The singular words of table and column names: words that say where a label lives, not what it is."""
    return frozenset(_sing(word) for name in names for word in normalize_text(name.replace("_", " ")).split())


def _fallback_ok(label: str, words: list[str], settings: TermSettings) -> bool:
    """A label "<fallback word> <rest>" read by its rest alone needs the fallback word near the rest in the text."""
    own = label.split()
    for phrase in sorted(settings.fallback_words, key=lambda w: -len(w.split())):
        prefix = normalize_text(phrase).split()
        if prefix and own[:len(prefix)] == prefix and len(own) > len(prefix):
            rest = own[len(prefix):]
            stops = _stops(settings)
            rest = [w for w in rest if w not in stops]
            starts = [i for i in range(len(words) - len(prefix) + 1) if words[i:i + len(prefix)] == prefix]
            return any(all(any(abs(j - i) <= len(prefix) + settings.fallback_reach for j, t in enumerate(words)
                               if t == w) for w in rest) for i in starts)
    return True


def _inside_name(original: str, label: str, names: frozenset[str]) -> bool:
    """A one-word label written capitalised only inside a longer proper name ("Alpha Beta" for a label "Alpha"): the
    neighbour is a capitalised word the label does not have, no word of a table or column name and no sentence start."""
    occurrences = list(re.finditer(rf"(?<![\w]){re.escape(label)}(?![\w])", original, re.IGNORECASE))
    if not occurrences:
        return False

    def foreign(word: str) -> bool:
        return word[:1].isupper() and normalize_text(word) != label and _sing(normalize_text(word)) not in names

    for match in occurrences:
        if not match.group()[:1].isupper():
            return False
        after = re.match(r"\s([^\W\d_]\w*)", original[match.end():])
        before = re.search(r"(^|[.!?]\s+|\S\s+)?([^\W\d_]\w*)\s$", original[:match.start()])
        joined = bool(after and foreign(after.group(1)))
        if before and before.group(1) and not re.match(r"[.!?]", before.group(1)) and foreign(before.group(2)):
            joined = True
        if not joined:
            return False
    return True


def _accept(kind: str | None, label: str, original: str, words: list[str], names: frozenset[str],
            settings: TermSettings) -> bool:
    """Whether a found kind of match stands: no label of numbers only, a distinctive word, a fallback word where the
    label starts with one, no one-word label inside a longer proper name."""
    if kind is None:
        return False
    stops = _stops(settings)
    content = [w for w in label.split() if w not in stops]
    if content and all(w.isdigit() for w in content):
        return False
    if names and content:
        distinct = [w for w in content if _sing(w) not in names]
        if not distinct or not any(w in words for w in distinct):
            return False
    if kind == "subset" and not _fallback_ok(label, words, settings):
        return False
    if len(label.split()) == 1 and kind != "exact" and _inside_name(original, label, names):
        return False
    return True


def _stops(settings: TermSettings) -> set[str]:
    return _stops_of(settings.stop_words)


@lru_cache(maxsize=16)
def _stops_of(words: tuple[str, ...]) -> frozenset[str]:
    return frozenset(normalize_text(word) for word in words)


_HYPHENED = re.compile(r"(?<!\w)[^\W_]+(?:-[^\W_]+)+(?!\w)")


def hyphen_joins(text: str) -> list[str]:
    """The hyphenated words of the text written as one word ("x-y" is "xy"): a hyphenated word also counts as its parts
    (which `norm_words` already splits) and as the joined word, so a label or a column name written without the hyphen
    still matches."""
    found: dict[str, None] = {}
    for match in _HYPHENED.finditer(text.casefold()):
        found.setdefault("".join(match.group().split("-")), None)
    return list(found)


def _kind(text: str, words: set[str], label: str, settings: TermSettings, extended: str = "") -> str | None:
    if text == label:
        return "exact"
    if len(label) < settings.min_label_chars:
        return None
    if f" {label} " in f" {extended or text} ":
        return "phrase"
    stops = _stops(settings)
    content = [word for word in label.split() if word not in stops]
    if content and all(word in words for word in content):
        return "subset"
    return None


def content_words(label: str, settings: TermSettings = TermSettings()) -> tuple[str, ...]:
    """The words of a normalised label that are no stop word: what the label covers of a text."""
    stops = _stops(settings)
    return tuple(word for word in label.split() if word not in stops)


def _tables_of(entry: CodeEntry, tables: list[str] | None) -> list[str]:
    if tables is None:
        return [entry.table]
    names = [name.strip().lower() for name in tables]
    if not entry.table:
        return names
    return [name for name in names if table_names(name, [entry.table])]


def match_terms(text: str, codebook: Codebook, tables: Iterable[str] | None = None,
                settings: TermSettings = TermSettings(), names: Iterable[str] = ()) -> list[TermMatch]:
    """Inputs: the text (question and context), a codebook, optionally the names of the tables at hand, and the
    settings. Returns the labels found in the text, best first: the label that covers the most content words
    first (a label of only stop words, such as "other", covers none), inside that exact (the label is the whole
    text, case and punctuation ignored) before phrase (the label as whole words inside the text) before subset (all
    the label's content words are among the text's words, never just one word of a longer label); on a tie the
    shorter label. With `tables`, entries of other tables are left out and an entry for every table is returned once per
    given table. At most `max_per_field` per table and field, and `max_matches` in all. `names` are the names at hand
    (the caller gives the TABLE names: the words of a column name stay distinctive, a column may be named after what
    a label says): their words are no distinctive part of a label, which needs a word of its own in the text. A
    hyphenated word of the text also counts as its parts and as the joined word ("x-y" as "x", "y" and "xy").
    A label of numbers only never matches; a label that starts with a fallback word ("other", "unknown"...) matches
    by its other words only next to that word; a one-word label inside a longer capitalised name does not match."""
    normalized = norm_words(text)
    if not normalized:
        return []
    joins = hyphen_joins(text)
    tokens = normalized.split() + joins
    words = set(tokens)
    extended = " ".join([normalized, *joins])
    name_words = _name_words(names)
    names = None if tables is None else list(tables)
    found: dict[tuple[str, str, str, str], TermMatch] = {}
    for entry in codebook.entries:
        label = norm_words(entry.label)
        kind = _kind(normalized, words, label, settings, extended) if label else None
        if not _accept(kind, label, text, tokens, name_words, settings):
            kind = None
        if kind is None:
            # The words in parentheses or after a dash are optional: the label without them.
            label = core_label(entry.label)
            kind = _kind(normalized, words, label, settings, extended) if label else None
            if not _accept(kind, label, text, tokens, name_words, settings):
                kind = None
        if kind is None:
            continue
        for table in _tables_of(entry, names):
            key = (table, entry.field, entry.code, label)
            if key in found:
                continue
            score = KIND_RANK[kind] + min(len(label.split()), 50) / 100
            found[key] = TermMatch(table, entry.field, entry.code, entry.label, kind, score, (codebook.ref(entry),), label)
    # The label that covers the most content words of the text wins, then the better kind, then the shorter label.
    ordered = sorted(found.values(), key=lambda m: (
        -len(content_words(m.words, settings)), -KIND_RANK[m.kind], len(m.words.split()),
        -len(m.label), m.table, m.field, m.code))
    per_field: dict[tuple[str, str], int] = {}
    kept = []
    for match in ordered:
        seen = per_field.get((match.table, match.field), 0)
        if seen < settings.max_per_field:
            per_field[(match.table, match.field)] = seen + 1
            kept.append(match)
    return kept[:max(settings.max_matches, 0)]


def term_facts(matches: Iterable[TermMatch]) -> list[Fact]:
    """Inputs: matches from `match_terms`. Returns one fact per match (topic "term"): the value is the canonical
    code; the name says the label, the field and the table it belongs to; the note says how it matched; the ref is the
    codebook row; the sentence is "<table>.<field> = <label> is code <code>"."""
    facts = []
    for match in matches:
        where = f"table {match.table}" if match.table else "any table"
        place = f"{match.table}.{match.field}" if match.table else match.field
        facts.append(Fact("term", f'the text mentions "{match.label}", code {match.code} of field {match.field} '
                                  f"of {where}", match.code, refs=match.refs, note=f"{match.kind} match",
                          sentence=f"{place} = {match.label} is code {match.code}"))
    return facts
