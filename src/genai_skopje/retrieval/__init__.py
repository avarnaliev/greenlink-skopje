"""Retrieval over the sources of one question (package V1, 15.11.2026).

    with IndexStore(data_dir, reader_settings, settings, cache_dir, tool_settings) as store:
        result = retrieve(question, manifest, data_dir, store=store, settings=settings)

Standard library only: SQLite with FTS5 for the words, tables for the field values and the ID tokens.
"""

from genai_skopje.retrieval.config import RetrievalSettings, load_retrieval_settings
from genai_skopje.retrieval.guides import Guide
from genai_skopje.retrieval.index import ColumnStats
from genai_skopje.retrieval.query import Query
from genai_skopje.retrieval.rank import Hit, RetrievalResult, ScoreParts, SourceMap, retrieve
from genai_skopje.retrieval.store import IndexStore, SourceProblem

__all__ = ["ColumnStats", "Guide", "Hit", "IndexStore", "Query", "RetrievalResult", "RetrievalSettings", "ScoreParts",
           "SourceMap", "SourceProblem", "load_retrieval_settings", "retrieve"]
