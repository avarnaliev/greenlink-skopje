"""Recognising and reading the tables of a question (family F02, 30.11.2026, experiment).

The tables are the question's sources that are not guides and that the table reader of the package reads as delimited
text (`.csv`, `.tsv`, `.txt`); the other text sources that are not guides (markdown, plain text, JSON, XML) are the
documents; with `tables_text_sources_only` a source that is not `.csv`, `.tsv`, `.txt`, `.md` or `.json` (so an
`.xml` too) is not this family's. A zip is not opened. The values are the exact text of the files, read with the table
reader of the package (its encoding detection, its row numbers) within limits: the size of one file, the rows of all
the tables together and the number of tables. A question whose sources are a GTFS feed is not this family's.
Nothing here knows any name of a particular data set.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath

from genai_skopje.config import ReaderSettings
from genai_skopje.dataset import DataError, Question, Source
from genai_skopje.gtfs.facts import Feed
from genai_skopje.gtfs.load import FeedError, _Rows, _table, candidates
from genai_skopje.readers import Input, ReadError
from genai_skopje.readers.dispatch import choose_reader, source_input
from genai_skopje.readers.encoding import text_blocks
from genai_skopje.retrieval.config import RetrievalSettings
from genai_skopje.retrieval.guides import is_guide
from genai_skopje.tables.base import normalize_name

# The reasons a question has no tables, as short codes of the trace.
GTFS_FEED = "gtfs_feed"
NO_TABLES = "no_tables"
OTHER_FORMATS = "other_formats"
TABLES_TOO_LARGE = "tables_too_large"
TABLES_UNREADABLE = "tables_unreadable"
_TABLE_SUFFIXES = (".csv", ".tsv", ".txt")
_TEXT_SUFFIXES = (".md", ".txt", ".json")
_DOCUMENT_READERS = ("text", "markdown", "json", "xml")
_CACHE_SIZE = 2


class TablesError(Exception):
    """The question has no tables that can be used; `code` says why."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class LoadedTables:
    tables: Feed
    # stem -> (the source, "": the source is the file itself).
    files: Mapping[str, tuple[Source, str]]
    # (file name, text) of the question's other non-guide text sources, in the order of the sources.
    documents: tuple[tuple[str, str], ...]


def _stem(used: Mapping[str, object], name: str) -> str:
    base = PurePosixPath(name.replace("\\", "/")).stem.lower() or "table"
    taken = {normalize_name(key) for key in used}
    stem, number = base, 1
    while normalize_name(stem) in taken:
        number += 1
        stem = f"{base}_{number}"
    return stem


def _document(inp: Input, readers: ReaderSettings, limit: int) -> str | None:
    """The text of a document up to `limit` characters (a JSON file whole, within the reader's limit), None when its
    reader is not a text one or it cannot be read."""
    try:
        spec = choose_reader(inp, readers)
        if spec.name not in _DOCUMENT_READERS:
            return None
        if spec.name == "json":
            if inp.size > readers.max_json_bytes:
                return None
            limit = readers.max_json_bytes
        parts: list[str] = []
        size = 0
        for block in text_blocks(inp, readers):
            parts.append(block)
            size += len(block)
            if size >= limit:
                break
        return "".join(parts)[:limit]
    except (DataError, OSError):
        return None


def read_tables(question: Question, manifest: Mapping[str, Source], data_dir, readers: ReaderSettings,
                retrieval: RetrievalSettings, *, max_file_bytes: int, max_rows: int, max_tables: int,
                doc_chars: int, cache_dir=None, skip_ids: frozenset[str] = frozenset(),
                text_only: bool = False) -> LoadedTables:
    """The tables and documents of the question, read; TablesError with the reason when there are no tables, or, with
    `text_only`, when a source that is not a guide is neither a table nor a text document (by its file extension)."""
    if candidates(question, manifest, data_dir, readers, retrieval, cache_dir, skip_ids):
        raise TablesError(GTFS_FEED)
    allowance = _Rows(max_rows)
    tables: dict[str, tuple] = {}
    files: dict[str, tuple[Source, str]] = {}
    documents: list[tuple[str, str]] = []
    for source_id in question.source_ids:
        source = manifest.get(source_id)
        if source is None or source_id in skip_ids or is_guide(source, retrieval):
            continue
        suffix = PurePosixPath(source.original_file.replace("\\", "/")).suffix.lower()
        if text_only and suffix not in _TABLE_SUFFIXES + _TEXT_SUFFIXES:
            raise TablesError(OTHER_FORMATS)
        try:
            inp = source_input(data_dir, source, readers, cache_dir)
            is_table = suffix in _TABLE_SUFFIXES and choose_reader(inp, readers).name == "table"
            if is_table and source.bytes > max_file_bytes:
                raise TablesError(TABLES_TOO_LARGE)
            if is_table:
                if len(tables) >= max_tables:
                    raise TablesError(TABLES_TOO_LARGE)
                stem = _stem(tables, source.original_file)
                tables[stem] = _table(inp, readers, allowance)
                files[stem] = (source, "")
        except FeedError as error:
            raise TablesError(TABLES_TOO_LARGE) from error
        except ReadError as error:
            if suffix in _TABLE_SUFFIXES:
                raise TablesError(TABLES_TOO_LARGE if error.kind == "too_large" else TABLES_UNREADABLE) from error
            continue
        except (DataError, OSError) as error:
            if suffix in _TABLE_SUFFIXES:
                raise TablesError(TABLES_UNREADABLE) from error
            continue
        if not is_table and len(documents) < max_tables and (text := _document(inp, readers, doc_chars)) is not None:
            documents.append((source.original_file, text))
    if not tables:
        raise TablesError(NO_TABLES)
    return LoadedTables(Feed(tables), files, tuple(documents))


_cache: dict[tuple, LoadedTables] = {}


def find_tables(question: Question, manifest: Mapping[str, Source], data_dir, readers: ReaderSettings,
                retrieval: RetrievalSettings, *, max_file_bytes: int, max_rows: int, max_tables: int,
                doc_chars: int, cache_dir=None, skip_ids: frozenset[str] = frozenset(),
                text_only: bool = False) -> LoadedTables:
    """`read_tables`, with the last results kept by the sources that were read and the limits."""
    key = (str(data_dir), tuple((sid, manifest[sid].sha256) for sid in question.source_ids if sid in manifest),
           skip_ids, max_file_bytes, max_rows, max_tables, doc_chars, text_only)
    if key not in _cache:
        loaded = read_tables(question, manifest, data_dir, readers, retrieval, max_file_bytes=max_file_bytes,
                             max_rows=max_rows, max_tables=max_tables, doc_chars=doc_chars, cache_dir=cache_dir,
                             skip_ids=skip_ids, text_only=text_only)
        if len(_cache) >= _CACHE_SIZE:
            _cache.pop(next(iter(_cache)))
        _cache[key] = loaded
    return _cache[key]
