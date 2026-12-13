"""Helpers for the reader tests: settings with a few limits changed, inputs built from bytes, and an input that
counts what is read. Every fixture is made inside the tests; no binary file is kept in the repo."""

import hashlib
import io
from dataclasses import replace
from pathlib import Path

from conftest import MANIFEST_COLUMNS, manifest_row, write_csv
from genai_skopje.config import ReaderSettings, load_reader_settings
from genai_skopje.readers import Input

DEFAULTS = load_reader_settings()


def source_dir(root: Path, sources: dict[str, tuple[str, bytes]], source_set: str = "Train") -> Path:
    """A data folder whose manifest has the real size and SHA256 of each source, as {id: (original, content)}."""
    data = root / "data"
    (data / "sources").mkdir(parents=True)
    rows = []
    for source_id, (original, content) in sources.items():
        (data / "sources" / f"{source_id}__{original}").write_bytes(content)
        rows.append(manifest_row(source_id, original, len(content), source_set, hashlib.sha256(content).hexdigest()))
    write_csv(data / "SourceManifest.csv", MANIFEST_COLUMNS, rows)
    return data


def settings(**changes: object) -> ReaderSettings:
    return replace(DEFAULTS, **changes)


def given(data: bytes | str, name: str = "file.txt") -> Input:
    return Input.from_bytes(data.encode("utf-8") if isinstance(data, str) else data, name)


class CountingInput(Input):
    """An input that adds up every byte read from it, over all the times it is opened."""

    def __init__(self, data: bytes, name: str) -> None:
        self.read_bytes = 0
        super().__init__(name, len(data), lambda: _Counting(data, self))


class _Counting(io.BytesIO):
    def __init__(self, data: bytes, owner: CountingInput) -> None:
        super().__init__(data)
        self._owner = owner

    def read(self, size: int | None = -1) -> bytes:
        block = super().read(size)
        self._owner.read_bytes += len(block)
        return block

    def read1(self, size: int = -1) -> bytes:
        block = super().read1(size)
        self._owner.read_bytes += len(block)
        return block

    def readinto(self, buffer) -> int:
        count = super().readinto(buffer)
        self._owner.read_bytes += count
        return count
