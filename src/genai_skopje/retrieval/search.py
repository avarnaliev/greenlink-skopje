"""Search in one source (package V1, 15.11.2026). Each function gives its own ranked list of piece IDs; rank.py
fuses them over all the sources of a question.

- exact: the question's ID tokens, then its word runs, equal to a whole field value; a key-like field first, then
  a value with fewer pieces. A value in more than exact_max_candidates pieces says nothing about which one is
  meant and is dropped.
- by_id: the ID tokens in the text of a piece, also as a phrase of words ("1/T6" as "1" "t6"); the pieces with
  more of them first. The same limit of candidates holds.
- bm25: the question's words, up to bm25_candidates.
- scan: in a large source, the ID tokens that no value matched, looked for among the ID tokens of the text of each
  piece stored in the index, within scan_max_hits and scan_max_seconds; only with scan_on_miss.
"""

import time
from dataclasses import dataclass

from genai_skopje.retrieval.config import RetrievalSettings
from genai_skopje.retrieval.index import Index
from genai_skopje.retrieval.query import Query, fts_match, id_tokens


@dataclass(frozen=True)
class ExactMatch:
    piece_id: int
    field: str
    key_like: bool


def exact(index: Index, query: Query, settings: RetrievalSettings) -> list[ExactMatch]:
    key_like = {column.name: column.key_like for column in index.columns()}
    ranked = []
    for order, token in enumerate(dict.fromkeys(query.ids + query.grams)):
        count = index.value_count(token)
        if not 0 < count <= settings.exact_max_candidates:
            continue
        for field, piece_id in index.value_pieces(token):
            ranked.append(((not key_like.get(field, False), count, order, piece_id),
                           ExactMatch(piece_id, field, key_like.get(field, False))))
    found: dict[int, ExactMatch] = {}
    for _, match in sorted(ranked, key=lambda item: item[0]):
        found.setdefault(match.piece_id, match)
    return list(found.values())


def by_id(index: Index, query: Query, settings: RetrievalSettings) -> list[int]:
    matched: dict[int, list[int]] = {}
    for order, token in enumerate(query.ids):
        pieces = set(index.id_pieces(token)) | set(index.phrase(token))
        if len(pieces) > settings.exact_max_candidates:
            continue
        for piece_id in pieces:
            matched.setdefault(piece_id, []).append(order)
    return sorted(matched, key=lambda piece_id: (-len(matched[piece_id]), matched[piece_id][0], piece_id))


def bm25(index: Index, query: Query, settings: RetrievalSettings) -> list[int]:
    return index.bm25(fts_match(query.terms), settings.bm25_candidates)


def scan(index: Index, query: Query, settings: RetrievalSettings) -> list[int]:
    if index.full or not settings.scan_on_miss:
        return []
    missing = {token for token in query.ids if index.value_count(token) == 0}
    if not missing:
        return []
    start, found = time.monotonic(), []
    for piece_id, text in index.texts():
        if time.monotonic() - start > settings.scan_max_seconds:
            break
        # Whole ID tokens: AB-6 is not AB-60 (review, 15.11.2026).
        if not missing.isdisjoint(id_tokens(text, settings.min_word_chars)):
            found.append(piece_id)
            if len(found) == settings.scan_max_hits:
                break
    return found
