"""The guides among a question's sources (package V1, 15.11.2026): a source whose name, without punctuation, holds
one of guide_name_patterns ("guide", "readme") and ends in one of guide_suffixes, such as SourceGuide.txt or
README.md. A guide says how to read the
other sources, so it is given apart from the hits: whole up to guide_whole_max_chars of text, else its best BM25
sections, at most guide_max_sections, in document order."""

from dataclasses import dataclass
from pathlib import PurePath

from genai_skopje.dataset import Source
from genai_skopje.readers import Chunk
from genai_skopje.retrieval.config import RetrievalSettings
from genai_skopje.retrieval.index import Index
from genai_skopje.retrieval.query import Query, fts_match


@dataclass(frozen=True)
class Guide:
    source_id: str
    file: str
    whole: bool
    chunks: tuple[Chunk, ...]


def is_guide(source: Source, settings: RetrievalSettings) -> bool:
    name = PurePath(source.original_file.casefold())
    letters = "".join(char for char in name.stem if char.isalnum())
    return name.suffix in settings.guide_suffixes and any(p in letters for p in settings.guide_name_patterns)


def guide_of(source: Source, index: Index, query: Query, settings: RetrievalSettings) -> Guide:
    whole = index.text_chars() <= settings.guide_whole_max_chars
    pieces = ([piece_id for piece_id, _ in index.texts()] if whole else
              sorted(index.bm25(fts_match(query.terms), settings.guide_max_sections)))
    return Guide(source.source_id, source.original_file, whole,
                 tuple(Chunk(source.source_id, source.original_file, index.piece(p)) for p in pieces))
