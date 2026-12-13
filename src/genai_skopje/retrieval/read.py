"""How retrieval reads a source (package V1, 15.11.2026): the reader chosen from the head of the file, and the
pieces through read_source, which checks the SHA256 first."""

import inspect
from collections.abc import Iterator
from pathlib import Path

from genai_skopje.config import ReaderSettings
from genai_skopje.dataset import Source
from genai_skopje.readers import Input, Piece, ReaderSpec, ReadError
from genai_skopje.readers.dispatch import choose_reader, read_source, source_input, with_source_id
from genai_skopje.readers.jsondoc import is_records, load_json
from genai_skopje.sources import source_path


def reader_of(data_dir: Path, source: Source, settings: ReaderSettings) -> ReaderSpec:
    """The reader of a source, from the head of its file. The path and the size are checked, not the SHA256: an
    index already built is reused without reading the whole file (package V1 plan, 15.11.2026)."""
    inp = Input.from_path(source_path(data_dir, source), source.original_file)
    try:
        return choose_reader(inp, settings)
    except ReadError as error:
        raise with_source_id(source, error) from error


def record_array(data_dir: Path, source: Source, settings: ReaderSettings) -> tuple[str, ...] | None:
    """The pointer of the one outermost array of records of a JSON source, or None when it has none or several: the
    JSON reader resolves a Key only then (review, 15.11.2026). Read whole, so only up to max_json_bytes."""
    document = load_json(source_input(data_dir, source, settings), settings)
    found = list(_record_arrays(document, ()))
    return found[0] if len(found) == 1 else None


def _record_arrays(node: object, tokens: tuple[str, ...]) -> Iterator[tuple[str, ...]]:
    # As the JSON reader's own walk: arrays inside a record belong to that record.
    if is_records(node):
        yield tokens
    elif isinstance(node, dict):
        for key, value in node.items():
            yield from _record_arrays(value, tokens + (key,))
    elif isinstance(node, list):
        for number, value in enumerate(node):
            yield from _record_arrays(value, tokens + (str(number),))


def source_pieces(data_dir: Path, source: Source, settings: ReaderSettings, cache_dir: Path | None) -> Iterator[Piece]:
    # The readers' own cache of pieces comes with a later package; it is passed on only once read_source takes it.
    extra = {"cache_dir": cache_dir} if "cache_dir" in inspect.signature(read_source).parameters else {}
    for chunk in read_source(data_dir, source, settings, **extra):
        yield chunk.piece
