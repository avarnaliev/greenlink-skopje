"""The hooks of the admitted descriptions on the dispatcher (round 013, 23.11.2026).

with_descriptions puts the descriptions a source admitted after its reader's pieces, and in place of a read the
readers do not support (a ReadError of kind unsupported, raised at once or while the pieces are read): a scanned
document or an image without OCR then has its descriptions only. with_described_place answers a Description locator
from the view, without asking the reader. Outside a view, or for a source that admitted nothing, both are the
dispatcher as it was. The cache of pieces never keeps a description: it is filled by the reader inside.
"""

import functools
from collections.abc import Callable, Iterator
from pathlib import Path

from genai_skopje.config import ReaderSettings
from genai_skopje.dataset import Source
from genai_skopje.locators import Description, Locator
from genai_skopje.readers import Chunk, ReaderSpec, ReadError
from genai_skopje.vision import view

Reading = Callable[[Path, Source, ReaderSettings, Path | None], Iterator[Chunk]]
Resolving = Callable[[Path, Source, Locator, ReaderSettings, Path | None], str | None]
_UNSUPPORTED = "unsupported"
# The reader of a source read for its descriptions alone: its pieces come from read_source, never from it.
DESCRIBED = ReaderSpec("described", 1, lambda inp, settings: iter(()), lambda inp, locator, settings: None)


def _then(chunks: Iterator[Chunk], described: list[Chunk]) -> Iterator[Chunk]:
    try:
        yield from chunks
    except ReadError as error:
        if error.kind != _UNSUPPORTED:
            raise
    yield from described


def with_descriptions(read: Reading) -> Reading:
    @functools.wraps(read)
    def reading(data_dir: Path, source: Source, settings: ReaderSettings,
                cache_dir: Path | None = None) -> Iterator[Chunk]:
        described = [Chunk(source.source_id, source.original_file, piece) for piece in view.pieces(source.sha256)]
        if not described:
            return read(data_dir, source, settings, cache_dir)
        try:
            chunks = read(data_dir, source, settings, cache_dir)
        except ReadError as error:
            if error.kind != _UNSUPPORTED:
                raise
            return iter(described)
        return _then(chunks, described)

    return reading


def with_described_place(resolve: Resolving) -> Resolving:
    @functools.wraps(resolve)
    def resolving(data_dir: Path, source: Source, locator: Locator, settings: ReaderSettings,
                  cache_dir: Path | None = None) -> str | None:
        if isinstance(locator, Description):
            return view.text(source.sha256, locator)
        return resolve(data_dir, source, locator, settings, cache_dir)

    return resolving
