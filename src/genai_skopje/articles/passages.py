"""Finding the sentences of an article that speak about a question part.

Pure text computation: folding, light stemming, BM25 ranking, whole-token number
matching. Stop words are a parameter.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence
from functools import lru_cache
from typing import Protocol, TypeVar

_DASH_RE = re.compile("[‐‑‒–—―−]")
_TOKEN_RE = re.compile(r"[a-z]*\d[a-z\d]*(?:[.,]\d+)*|[a-z]+")
_VOWELS = "aeiouy"
_K1 = 1.2
_B = 0.75


class SentenceLike(Protocol):
    """Any object with the text and page of a sentence."""

    @property
    def text(self) -> str: ...

    @property
    def page(self) -> int: ...


S = TypeVar("S", bound=SentenceLike)


def fold(text: str) -> str:
    """Lower case, accents removed, unicode dashes turned into ``-``."""
    lowered = text.lower()
    if lowered.isascii():  # no accents and no unicode dashes: nothing to fold (and no per-character work)
        return lowered
    decomposed = unicodedata.normalize("NFKD", lowered)
    plain = "".join(c for c in decomposed if not unicodedata.combining(c))
    return _DASH_RE.sub("-", plain)


def _stem(word: str) -> str:
    if len(word) <= 3 or any(c.isdigit() for c in word):
        return word
    if word.endswith("ies") and len(word) > 4:
        word = word[:-3] + "y"
    elif word.endswith("sses"):
        word = word[:-2]
    elif word.endswith(("ches", "shes", "xes", "zes")):
        word = word[:-2]
    elif word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    for suffix, shortest in (("ing", 5), ("ed", 4)):
        if (
            word.endswith(suffix)
            and len(word) > shortest
            and any(c in _VOWELS for c in word[: -len(suffix)])
        ):
            word = word[: -len(suffix)]
            break
    for suffix, tail in _DERIVED:
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            word = word[:-len(suffix)] + tail
            break
    if word.endswith("e") and len(word) > 4:
        word = word[:-1]
    if len(word) > 3 and word[-1] == word[-2] and word[-1] not in _VOWELS + "s":
        word = word[:-1]
    return word


# Derivational suffixes of a word, with what is put in their place: "fish" meets "fishable" and "fishability",
# "migrate" meets "migration".
_DERIVED = (("ability", ""), ("ibility", ""), ("able", ""), ("ible", ""), ("ation", "at"), ("ment", ""), ("ness", ""),
            ("ity", ""))
# A run of lowercase words joined by hyphens, read in one pass (a pattern that needs a hyphen would rescan every run of
# letters from each of its positions).
_CHAIN_RE = re.compile(r"[a-z]+(?:-[a-z]+)*")


def words(text: str, stop: tuple[str, ...], numbers: tuple[str, ...] = (), max_token: int | None = None) -> list[str]:
    """Folded word tokens, stop words out, lightly stemmed; numbers stay as printed. A hyphenated word gives its
    parts and, after them, the joined form ("well-kept": well, kept, wellkept). `numbers` are "word=digits" entries:
    a number word is written as its digits ("one hour" and "1-hour" both give 1, hour). A token (or a hyphenated
    word) longer than `max_token` characters is no word. The time is linear in the text."""
    return list(_words(text, stop, numbers, max_token))


@lru_cache(maxsize=128)
def _words(text: str, stop: tuple[str, ...], numbers: tuple[str, ...], max_token: int | None) -> tuple[str, ...]:
    """The tokens of `words`, cached."""
    stops = {fold(s) for s in stop}
    spelled = dict(entry.split("=", 1) for entry in numbers if "=" in entry)
    folded = fold(text)
    out: list[str] = []
    for token in _TOKEN_RE.findall(folded):
        if max_token is not None and len(token) > max_token:
            continue
        token = spelled.get(token, token)
        if token in stops:
            continue
        stem = _stem(token)
        if stem not in stops:
            out.append(stem)
    for chain in _CHAIN_RE.findall(folded):
        if "-" not in chain or (max_token is not None and len(chain) > max_token):
            continue
        stem = _stem(chain.replace("-", ""))
        if stem not in stops:
            out.append(stem)
    return tuple(out)


def best_sentences(
    part: str, sentences: Sequence[S], stop: tuple[str, ...], limit: int, extra: str = "", weight: float = 0.0,
    numbers: tuple[str, ...] = (), b: float = _B, max_token: int | None = None
) -> list[tuple[S, float]]:
    """The ``limit`` sentences that best match ``part`` by BM25 (k1 1.2, b 0.75), plus ``weight`` times the BM25 of
    the words of ``extra`` that the part does not have (the rest of the question).

    The idf is computed over the given sentences. Equal scores keep page then
    input order; sentences that score 0 are dropped.
    """
    query = list(dict.fromkeys(words(part, stop, numbers, max_token)))
    more = [w for w in dict.fromkeys(words(extra, stop, numbers, max_token)) if w not in query] if weight > 0 else []
    docs = [words(s.text, stop, numbers, max_token) for s in sentences]
    if limit <= 0 or not (query or more) or not docs:
        return []
    total = sum(len(d) for d in docs)
    if total == 0:
        return []
    avg = total / len(docs)
    count = len(docs)
    idf = {}
    for term in [*query, *more]:
        df = sum(1 for d in docs if term in d)
        idf[term] = math.log(1 + (count - df + 0.5) / (df + 0.5))
    scored: list[tuple[float, int, int, S]] = []
    for index, (sentence, doc) in enumerate(zip(sentences, docs)):
        score = 0.0
        for term, scale in [*((t, 1.0) for t in query), *((t, weight) for t in more)]:
            tf = doc.count(term)
            if tf:
                norm = tf + _K1 * (1 - b + b * len(doc) / avg)
                score += scale * idf[term] * tf * (_K1 + 1) / norm
        if score > 0:
            scored.append((score, sentence.page, index, sentence))
    scored.sort(key=lambda row: (-round(row[0], 12), row[1], row[2]))
    return [(row[3], row[0]) for row in scored[:limit]]


def sentences_with(numbers: Sequence[str], sentences: Sequence[S]) -> list[S]:
    """Sentences that contain every printed number as a whole token.

    ``12.5`` matches ``12.5%`` and ``12.5 [`` but not ``112.5`` or ``12.55``.
    """
    if not numbers or any(not n for n in numbers):
        return []
    patterns = [
        re.compile(r"(?<!\w)(?<!\d[.,])" + re.escape(n) + r"(?!\d)(?![.,]\d)")
        for n in numbers
    ]
    return [s for s in sentences if all(p.search(s.text) for p in patterns)]
