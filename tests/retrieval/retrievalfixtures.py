"""Helpers for the retrieval tests: settings with a few limits changed, sources and data folders built inside the
tests. No binary file is kept in the repo."""

import hashlib
from dataclasses import replace
from pathlib import Path

from conftest import MANIFEST_COLUMNS, manifest_row, write_csv
from genai_skopje.dataset import Source
from genai_skopje.retrieval.config import RetrievalSettings, load_retrieval_settings

DEFAULTS = load_retrieval_settings()


def settings(**changes: object) -> RetrievalSettings:
    return replace(DEFAULTS, **changes)


def source(source_id: str, original: str = "table.csv", content: bytes = b"", source_set: str = "Train") -> Source:
    return Source(source_id, f"sources/{source_id}__{original}", source_set, original, "City", "CC BY 4.0",
                  len(content), hashlib.sha256(content).hexdigest())


def data_folder(root: Path, sources: dict[str, tuple[str, bytes]], source_set: str = "Train") -> Path:
    """A data folder whose manifest has the real size and SHA256 of each source, as {id: (original, content)}."""
    data = root / "data"
    (data / "sources").mkdir(parents=True, exist_ok=True)
    rows = []
    for source_id, (original, content) in sources.items():
        (data / "sources" / f"{source_id}__{original}").write_bytes(content)
        rows.append(manifest_row(source_id, original, len(content), source_set, hashlib.sha256(content).hexdigest()))
    write_csv(data / "SourceManifest.csv", MANIFEST_COLUMNS, rows)
    return data
