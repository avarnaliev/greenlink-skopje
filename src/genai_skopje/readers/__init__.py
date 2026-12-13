"""The source readers (package B1a): what they read from and what they give back.

A reader turns an Input into Pieces, each with a locator and at most max_chunk_chars of text; the dispatcher
attaches the source ID and the original file name, which makes a Chunk with a citation for the evidence line.
"""

import io
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import BinaryIO

from genai_skopje.config import ReaderSettings
from genai_skopje.dataset import DataError
from genai_skopje.locators import Locator, format_locator

Scalar = str | int | float | bool | None
# damaged: not what its format says; encoding: no configured text encoding fits; too_large: over a limit of the
# settings; unsupported: a format of a later package (15.11.2026).
READ_ERROR_KINDS = ("damaged", "encoding", "too_large", "unsupported")


class ReadError(DataError):
    """A source cannot be read; `kind` is one of READ_ERROR_KINDS. The message never quotes the content."""

    def __init__(self, kind: str, message: str) -> None:
        if kind not in READ_ERROR_KINDS:
            raise ValueError(f"A read error is one of {', '.join(READ_ERROR_KINDS)}, not {kind}.")
        super().__init__(message)
        self.kind = kind


@dataclass(frozen=True)
class Piece:
    locator: Locator
    text: str
    # (name, value) of a record, by the names a Key locator uses, e.g. "properties.reference".
    fields: tuple[tuple[str, Scalar], ...] = ()
    # The text goes on from the previous piece: a line, row or record cut at max_chunk_chars, which joins again
    # without a break (decision of 15.11.2026).
    continued: bool = False


@dataclass(frozen=True)
class Chunk:
    source_id: str
    file: str
    piece: Piece

    @property
    def citation(self) -> str:
        """`file, locator`, the middle part of an evidence line."""
        return f"{self.file}, {format_locator(self.piece.locator)}"


class Input:
    """The bytes of one source, opened as often as a reader needs. `name` is the original file name: its suffix
    is a hint, the content decides (15.11.2026)."""

    def __init__(self, name: str, size: int, opener: Callable[[], BinaryIO], path: Path | None = None) -> None:
        self.name, self.size, self._opener, self.path = name, size, opener, path
        self.suffix = PurePath(name).suffix.lower()
        self._head = b""
        self._head_asked = 0

    @classmethod
    def from_path(cls, path: Path, name: str | None = None) -> "Input":
        return cls(name or path.name, path.stat().st_size, lambda: path.open("rb"), path=path)

    @classmethod
    def from_bytes(cls, data: bytes, name: str) -> "Input":
        return cls(name, len(data), lambda: io.BytesIO(data))

    def open(self) -> BinaryIO:
        return self._opener()

    def head(self, n: int) -> bytes:
        """The first n bytes; read once, since the dispatcher and the sniffers all look at them."""
        if n > self._head_asked:
            with self.open() as handle:
                self._head = handle.read(n)
            self._head_asked = n
        return self._head[:n]


@dataclass(frozen=True)
class ReaderSpec:
    name: str
    # Raised when a reader gives other pieces for the same bytes, so a cache of pieces knows to read again.
    version: int
    read: Callable[[Input, ReaderSettings], Iterator[Piece]]
    # The text a locator points at, or None when the source has no such place.
    resolve: Callable[[Input, Locator, ReaderSettings], str | None]
    # The text encoding a reader of text decodes with; None for a reader of binary files, such as workbooks
    # (package B1b, 15.11.2026).
    encoding: Callable[[Input, ReaderSettings], str] | None = None
