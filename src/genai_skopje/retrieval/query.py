"""What a question asks for (package V1, 15.11.2026): its words, its ID tokens and the files of its sources that it
names. Built from the question alone; nothing here knows any particular question."""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import PurePath

from genai_skopje.dataset import Source
from genai_skopje.retrieval.config import RetrievalSettings

_WORD = re.compile(r"\w+")
# An ID token holds a digit; "/" and "-" between word characters keep it one token, as in 1912/A1 or 2026-06-23,
# and "." between two digits, as in 23.06.2026, 12.5 or v1.2.3. A dot after a letter or before one is no part of a
# token: "бр.12" is "бр" and "12", "2019.The" is "2019" (reviews, 15.11.2026). The index finds the IDs of a piece's
# text with the same pattern.
_TOKEN = re.compile(r"\w+(?:(?:[/-]|(?<=\d)\.(?=\d))\w+)*")
_DIGIT = re.compile(r"\d")


@dataclass(frozen=True)
class Query:
    text: str
    # Folded words, without stop words and repeats, at most max_query_terms.
    terms: tuple[str, ...]
    # Folded ID tokens, outside the named file names.
    ids: tuple[str, ...]
    # The source IDs whose file the question names, in the order of the sources.
    mentioned: tuple[str, ...]
    # Runs of words looked up as whole field values, longest first.
    grams: tuple[str, ...] = ()


def id_tokens(text: str, min_chars: int) -> list[str]:
    """The folded ID tokens of `text`, in order, with repeats."""
    return [token for token in (m.group().casefold() for m in _TOKEN.finditer(text))
            if len(token) >= min_chars and _DIGIT.search(token)]


def words(text: str) -> list[str]:
    return [word.casefold() for word in _WORD.findall(text)]


def parse_query(text: str, sources: Sequence[Source], settings: RetrievalSettings) -> Query:
    folded = text.casefold()
    mentioned, spans = [], []
    for source in sources:
        found = _named(folded, source.original_file.casefold(), settings.file_stem_min_chars)
        if found:
            mentioned.append(source.source_id)
            spans += found
    # A file name is cut out before the IDs and the value grams are read: a date in it is neither (package V1 plan
    # and review, 15.11.2026).
    rest = "".join(" " if any(start <= i < end for start, end in spans) else char for i, char in enumerate(folded))
    stop = set(settings.stop_words)
    terms = [w for w in words(text) if len(w) >= settings.min_word_chars and w not in stop]
    return Query(text, _first(terms, settings.max_query_terms),
                 _first(id_tokens(rest, settings.min_word_chars), settings.max_query_terms), tuple(mentioned),
                 _grams(words(rest), settings))


def _grams(sequence: list[str], settings: RetrievalSettings) -> tuple[str, ...]:
    """Runs of up to value_ngram_max words, longest first; a run of stop words or a short word alone is none."""
    stop = set(settings.stop_words)
    grams = []
    for n in range(settings.value_ngram_max, 0, -1):
        for start in range(len(sequence) - n + 1):
            run = sequence[start:start + n]
            if any(w not in stop for w in run) and (n > 1 or len(run[0]) >= settings.min_word_chars):
                grams.append(" ".join(run))
    return tuple(dict.fromkeys(grams))


def fts_match(terms: Sequence[str]) -> str | None:
    """An FTS5 query that matches any of the terms. Every term is a quoted phrase ('"' doubled), so no word of a
    question is read as FTS5 syntax (NEAR, AND, *, ^, :, parentheses); None without terms."""
    if not terms:
        return None
    return " OR ".join('"' + term.replace('"', '""') + '"' for term in terms)


def _named(folded: str, name: str, stem_min_chars: int) -> list[tuple[int, int]]:
    """The spans of `folded` where the file is named: the whole name, or its stem when that is long enough. A name
    ends where no word goes on: plan.csvx and plan.csv.bak are other files."""
    stem = PurePath(name).stem
    spans = []
    for part in (name, stem) if len(stem) >= stem_min_chars and stem != name else (name,):
        if part:
            spans += [m.span() for m in re.finditer(rf"(?<!\w){re.escape(part)}(?!\w|\.\w)", folded)]
    return spans


def _first(items: Iterable[str], limit: int) -> tuple[str, ...]:
    return tuple(dict.fromkeys(items))[:limit]
