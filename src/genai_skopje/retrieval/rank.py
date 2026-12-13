"""retrieve(): the pieces of a question's own sources that best match it (package V1, 15.11.2026).

Only the sources the question names are opened. Each one's lists (search.py) are fused by reciprocal rank:
score = sum of weight / (rrf_k + rank) over the lists a piece is in, plus weight_file / (rrf_k + 1) when the
question names the piece's file. A tie goes to the piece with more words of the question, then to the source named
first. A piece found by its value in a key-like field is cited by that key (`file, reference=TPO453`) when the
value is in no other piece, is written without spaces at its ends, the key can be written and the source's reader
resolves keys (a table, SQLite, GeoPackage, IFC, GeoJSON, GML, or JSON with one array of records); any other piece
by its own locator. The source ID and the file of a hit are always those of the question's source: two sources with
the same content share an index.
"""

import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from genai_skopje.dataset import Question, Source
from genai_skopje.locators import Feature, Key, Locator, Pointer, can_format, format_locator
from genai_skopje.readers import Chunk, Piece
from genai_skopje.retrieval.config import RetrievalSettings
from genai_skopje.retrieval.guides import Guide, guide_of, is_guide
from genai_skopje.retrieval.index import ColumnStats, Index
from genai_skopje.retrieval.query import Query, id_tokens, parse_query, words
from genai_skopje.retrieval.search import ExactMatch, bm25, by_id, exact, scan
from genai_skopje.retrieval.store import IndexStore, SourceProblem


@dataclass(frozen=True)
class ScoreParts:
    # The rank of the piece in each list of its source, None when it is not in it.
    exact_rank: int | None
    id_rank: int | None
    bm25_rank: int | None
    mentioned_file: bool
    terms_matched: int
    # Found by the scan of a large source; ranked in the ID list.
    scanned: bool
    rrf: float


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    # What the evidence line cites: a Key, or the piece's own locator.
    locator: Locator
    score: float
    parts: ScoreParts
    # The question's terms and ID tokens in the piece's text, folded.
    matched: tuple[str, ...]

    @property
    def source_id(self) -> str:
        return self.chunk.source_id

    @property
    def citation(self) -> str:
        """`file, locator`, the middle part of an evidence line."""
        return f"{self.chunk.file}, {format_locator(self.locator)}"


@dataclass(frozen=True)
class SourceMap:
    source_id: str
    file: str
    reader: str
    pieces: int
    full: bool
    columns: tuple[ColumnStats, ...]


@dataclass(frozen=True)
class RetrievalResult:
    question_id: str
    query: Query
    hits: tuple[Hit, ...]
    # The guides among the sources, never among the hits.
    guides: tuple[Guide, ...]
    maps: tuple[SourceMap, ...]
    problems: tuple[SourceProblem, ...]
    seconds: float


@dataclass
class _Candidate:
    position: int
    source: Source
    index: Index
    piece_id: int
    exact: ExactMatch | None = None
    exact_rank: int | None = None
    id_rank: int | None = None
    bm25_rank: int | None = None
    scanned: bool = False


def retrieve(question: Question, sources: Mapping[str, Source], data_dir: Path, *, store: IndexStore,
             settings: RetrievalSettings) -> RetrievalResult:
    start = time.perf_counter()
    if Path(data_dir).resolve() != Path(store.data_dir).resolve():
        raise ValueError("retrieve() reads the data folder of its index store, not another one.")
    own = [sources[source_id] for source_id in dict.fromkeys(question.source_ids)]
    query = parse_query(question.question, own, settings)
    candidates: dict[tuple[int, int], _Candidate] = {}
    maps, problems, guides = [], [], []
    for position, source in enumerate(own):
        index = store.get(source)
        if isinstance(index, SourceProblem):
            problems.append(index)
            continue
        maps.append(SourceMap(source.source_id, source.original_file, index.reader, index.pieces, index.full,
                              index.columns()))
        if is_guide(source, settings):
            guides.append(guide_of(source, index, query, settings))
        else:
            _collect(candidates, position, source, index, query, settings)
    hits = sorted((_hit(c, query, settings, store) for c in candidates.values()),
                  key=lambda item: (-item[0].score, -item[0].parts.terms_matched, item[1], item[2]))
    return RetrievalResult(question.id, query, tuple(hit for hit, _, _ in hits[:settings.top_k]), tuple(guides),
                           tuple(maps), tuple(problems), time.perf_counter() - start)


def _collect(candidates: dict[tuple[int, int], _Candidate], position: int, source: Source, index: Index, query: Query,
             settings: RetrievalSettings) -> None:
    def candidate(piece_id: int) -> _Candidate:
        return candidates.setdefault((position, piece_id), _Candidate(position, source, index, piece_id))

    # A weight of 0 turns a list off (package V1 plan, 15.11.2026).
    if settings.weight_exact > 0:
        for rank, match in enumerate(exact(index, query, settings), start=1):
            found = candidate(match.piece_id)
            found.exact, found.exact_rank = match, rank
    if settings.weight_id > 0:
        listed = by_id(index, query, settings)
        scanned = [piece_id for piece_id in scan(index, query, settings) if piece_id not in listed]
        for rank, piece_id in enumerate(listed + scanned, start=1):
            found = candidate(piece_id)
            found.id_rank, found.scanned = rank, piece_id in scanned
    if settings.weight_bm25 > 0:
        for rank, piece_id in enumerate(bm25(index, query, settings), start=1):
            candidate(piece_id).bm25_rank = rank


def _hit(candidate: _Candidate, query: Query, settings: RetrievalSettings,
         store: IndexStore) -> tuple[Hit, int, int]:
    piece = candidate.index.piece(candidate.piece_id)
    mentioned = candidate.source.source_id in query.mentioned
    score = sum(weight / (settings.rrf_k + rank) for weight, rank in (
        (settings.weight_exact, candidate.exact_rank), (settings.weight_id, candidate.id_rank),
        (settings.weight_bm25, candidate.bm25_rank)) if rank is not None)
    score += settings.weight_file / (settings.rrf_k + 1) if mentioned else 0.0
    present = set(words(piece.text))
    ids = set(id_tokens(piece.text, settings.min_word_chars))
    matched = tuple(dict.fromkeys([t for t in query.terms if t in present] + [t for t in query.ids if t in ids]))
    terms = sum(t in present for t in query.terms)
    parts = ScoreParts(candidate.exact_rank, candidate.id_rank, candidate.bm25_rank, mentioned, terms,
                       candidate.scanned, score)
    chunk = Chunk(candidate.source.source_id, candidate.source.original_file, piece)
    return (Hit(chunk, _locator(candidate, piece, store), score, parts, matched), candidate.position,
            candidate.piece_id)


def _locator(candidate: _Candidate, piece: Piece, store: IndexStore) -> Locator:
    match = candidate.exact
    if match is None or not match.key_like:
        return piece.locator
    # The value as the source writes it: the reader compares it whole, spaces and all (review, 15.11.2026).
    value = candidate.index.field_value(candidate.piece_id, match.field)
    if (value is None or value != value.strip()
            or candidate.index.field_value_count(match.field, value.casefold()) != 1
            or not _key_resolves(candidate, piece, store)):
        return piece.locator
    key = Key(match.field, value)
    return key if can_format(key) else piece.locator


def _key_resolves(candidate: _Candidate, piece: Piece, store: IndexStore) -> bool:
    """Whether the reader of the source finds a Key again (reviews, 15.11.2026): a table, SQLite, GeoPackage or IFC
    always; a GeoJSON or GML feature within the reader's whole/stream size limit, JSON only in its one array of
    records; CityJSON and ZIP never. A .geojson file may hold plain JSON: only a Feature piece is GeoJSON."""
    reader, source = candidate.index.reader, candidate.source
    if reader in ("table", "sqlite", "gpkg", "ifc"):
        return True
    if reader == "gml":
        return isinstance(piece.locator, Feature)
    if reader not in ("geojson", "json") or source.bytes > store.reader_settings.max_json_bytes:
        return False
    if reader == "geojson" and isinstance(piece.locator, Feature):
        return True
    array = store.record_array(source)
    return (array is not None and isinstance(piece.locator, Pointer) and len(piece.locator.tokens) == len(array) + 1
            and piece.locator.tokens[:-1] == array)
