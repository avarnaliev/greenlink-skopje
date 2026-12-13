"""Maps a manifest entry to its file, refusing anything outside the sources folder, of the wrong size or hash."""

import contextlib
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path, PurePath

from genai_skopje.dataset import DataError, Source

SOURCES_FOLDER = "sources"
# The notes of verified sources, in the cache folder of their hash (package B1b, 15.11.2026).
META_FILE = "meta.json"
# A manifest hash names a cache folder only when it is one: never a path of its own.
_SHA256 = re.compile(r"[0-9a-f]{64}")


def source_path(data_dir: Path, source: Source) -> Path:
    if PurePath(source.file).is_absolute():
        raise DataError(f"{source.source_id}: the manifest path {source.file} must be relative.")
    root = (data_dir / SOURCES_FOLDER).resolve()
    path = (data_dir / source.file).resolve()
    if not path.is_relative_to(root):
        raise DataError(f"{source.source_id}: {source.file} points outside the {SOURCES_FOLDER} folder.")
    if not path.is_file():
        raise DataError(f"{source.source_id}: {source.file} not found in {data_dir}.")
    size = path.stat().st_size
    if size != source.bytes:
        raise DataError(f"{source.source_id}: {source.file} has {size} bytes, the manifest says {source.bytes}.")
    return path


def cache_folder(cache_dir: Path | None, sha256: str) -> Path | None:
    """The cache folder of a source's hash, or None without a cache or with a hash that is not 64 hex digits."""
    return cache_dir / sha256 if cache_dir is not None and _SHA256.fullmatch(sha256) else None


def file_sha256(path: Path, block_bytes: int) -> str:
    """The SHA-256 of a file read in blocks, so a large source never sits in memory whole (15.11.2026)."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(block_bytes):
            digest.update(block)
    return digest.hexdigest()


def verify_sha256(path: Path, source: Source, block_bytes: int, cache_dir: Path | None = None) -> None:
    """With a cache, a file verified before with the same size and modification time is not hashed again: the cache
    notes [size, mtime_ns] per verified path (deferred note 13, package B1b, 15.11.2026). A file changed in place
    that keeps both is not noticed; the hash is computed again whenever either differs."""
    # Not inside source_path: the devset tests write manifests with a fake hash (package B1a plan, 15.11.2026).
    # The message names the file only, never its content.
    folder = cache_folder(cache_dir, source.sha256)
    stat = path.stat()
    key, seen = str(path.resolve()), [stat.st_size, stat.st_mtime_ns]
    notes = _notes(folder) if folder is not None else {}
    if notes.get(key) == seen:
        return
    if file_sha256(path, block_bytes) != source.sha256:
        raise DataError(f"{source.source_id}: {source.file} does not match its manifest SHA256.")
    if folder is not None:
        _write_notes(folder, notes | {key: seen})


def _notes(folder: Path) -> dict:
    # Anything but a JSON object is no notes: the file is hashed again and the notes rewritten.
    try:
        notes = json.loads((folder / META_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return notes if isinstance(notes, dict) else {}


def _write_notes(folder: Path, notes: dict) -> None:
    # Written whole and renamed, so a reader never sees half a file; a cache that cannot be written is no error.
    try:
        folder.mkdir(parents=True, exist_ok=True)
        handle, name = tempfile.mkstemp(prefix=META_FILE, suffix=".tmp", dir=folder)
    except OSError:
        return
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            json.dump(notes, out)
        os.replace(name, folder / META_FILE)
    except OSError:
        with contextlib.suppress(OSError):
            Path(name).unlink(missing_ok=True)
