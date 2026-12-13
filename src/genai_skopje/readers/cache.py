"""The cache of pieces (package B1b, 15.11.2026).

A complete, successful read of a source is written to <cache>/<sha256>/<reader>-v<version>-<fingerprint>.jsonl.gz:
a line {"l": locator, "t": text, "f": [[name, value], ...]} per piece, with "c": 1 when the piece goes on from the
one before (format 2, decision of 15.11.2026), and a last line {"end": N, "sha256": digest of the piece lines}.
The file is written to a temporary name and renamed when the read ends, so a read that stops early or fails leaves
nothing. The cache is an aid only: a file that cannot be written leaves the read as it was.
"""

import contextlib
import dataclasses
import functools
import gzip
import hashlib
import json
import os
import tempfile
import zlib
from collections.abc import Iterable, Iterator
from json.decoder import scanstring
from pathlib import Path

from genai_skopje.config import ReaderSettings
from genai_skopje.locators import Locator, LocatorError, can_format, format_locator, parse_locator
from genai_skopje.readers import Input, Piece, ReaderSpec, ReadError
from genai_skopje.readers.ocrengine import ocr_ready
from genai_skopje.sources import cache_folder

SUFFIX = ".jsonl.gz"
# Raised when the lines of the file change, so a cache of the old format is read again: 2 marks continuations.
CACHE_FORMAT = 2
_TEMP_SUFFIX = ".tmp"
# Speed over size: a cold read must stay close to a read without the cache (package B1b plan, 15.11.2026).
_COMPRESS_LEVEL = 1
_FINGERPRINT_CHARS = 16
_BLOCK_BYTES = 1 << 20
# How json.dumps starts a piece line; the writer below and lookup agree on it.
_LOCATOR_START = b'{"l": "'
# The settings that never change a piece; every other setting is in the fingerprint, so a new setting is in it
# unless it is listed here (package B1b plan, 15.11.2026). The OCR models are in it by their pin, never by their
# folder (round 013, 23.11.2026).
NOT_IN_FINGERPRINT = ("hash_block_bytes", "ocr_models_dir")
_PACKAGE = Path(__file__).resolve().parents[1]
# The code that decides the pieces: the readers, the locators and the workbook cells.
_CODE = ("readers/*.py", "locators.py", "sheets.py")


def code_files() -> list[Path]:
    return sorted({path for pattern in _CODE for path in _PACKAGE.glob(pattern)})


@functools.cache
def code_fingerprint() -> str:
    """A hash of the reader code: a change of code reads every source again, even when the version was not raised."""
    digest = hashlib.sha256()
    for path in code_files():
        digest.update(path.relative_to(_PACKAGE).as_posix().encode() + b"\x00" + path.read_bytes() + b"\x00")
    return digest.hexdigest()


def fingerprint(settings: ReaderSettings) -> str:
    """What the pieces depend on besides the bytes and the reader version: the settings, the code, the format and
    whether the OCR can run (review 1, D1, 23.11.2026)."""
    values = {name: value for name, value in dataclasses.asdict(settings).items() if name not in NOT_IN_FINGERPRINT}
    text = json.dumps([values, code_fingerprint(), CACHE_FORMAT, ocr_ready(settings)], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:_FINGERPRINT_CHARS]


def cache_file(cache_dir: Path | None, sha256: str, spec: ReaderSpec, settings: ReaderSettings) -> Path | None:
    """The cache file of a source read by `spec`, or None without a cache folder or a usable hash."""
    folder = cache_folder(cache_dir, sha256)
    return None if folder is None else folder / f"{spec.name}-v{spec.version}-{fingerprint(settings)}{SUFFIX}"


def cached_read(cache_dir: Path | None, sha256: str, spec: ReaderSpec, inp: Input,
                settings: ReaderSettings) -> Iterator[Piece]:
    """The reader's pieces. With a cache folder they come from the cache when it holds them, else they are
    written to it as they pass."""
    return open_pieces(cache_dir, sha256, spec, inp, settings)[0]


def open_pieces(cache_dir: Path | None, sha256: str, spec: ReaderSpec, inp: Input,
                settings: ReaderSettings) -> tuple[Iterator[Piece], bool]:
    """(the pieces, whether they come from the cache)."""
    target = cache_file(cache_dir, sha256, spec, settings)
    if target is None:
        return spec.read(inp, settings), False
    if intact(target):
        return _loaded(target), True
    # Absent or damaged: read again; the new file replaces a damaged one.
    return _written(spec.read(inp, settings), target), False


def lookup(cache_dir: Path | None, sha256: str, spec: ReaderSpec, inp: Input, settings: ReaderSettings,
           locators: Iterable[Locator]) -> dict[Locator, str] | None:
    """The text at each locator that pieces of the source carry: all those pieces, never cut, a piece and its
    continuations joined as they were before the cut and other pieces by a line break, in one pass over the cache
    file, which is built first when it is absent (notes 11 and 12, package B1b, 15.11.2026). A locator no piece
    carries is left out. None when there is no cache or it cannot be written, also when the source cannot be read
    whole: its reader then resolves what it can, as without a cache (review, 15.11.2026).

    A piece with fields starts a record, and the pieces after it without fields are the rest of that record, such
    as a long row cut in two. A later record with the same locator is another place, such as a row of a sheet whose
    name is cited as an earlier sheet's: the locator names the first, as the reader resolves it (review,
    15.11.2026)."""
    target = cache_file(cache_dir, sha256, spec, settings)
    if target is None:
        return None
    if not intact(target):
        try:
            for _ in _written(spec.read(inp, settings), target):
                pass
        except ReadError:
            return None
        if not intact(target):
            return None
    wanted: dict[str, Locator] = {}
    for locator in locators:
        if can_format(locator):
            wanted[format_locator(locator)] = locator
    found: dict[Locator, list[str]] = {}
    closed: set[Locator] = set()
    with gzip.open(target, "rb") as handle:
        for line in handle:
            # Only the locator is decoded on every line; the rest only where it is wanted.
            if not line.startswith(_LOCATOR_START):
                continue
            try:
                text = scanstring(line.decode("ascii"), len(_LOCATOR_START))[0]
                if text not in wanted or wanted[text] in closed:
                    continue
                locator, entry = wanted[text], json.loads(line)
                if entry["f"] and locator in found:
                    closed.add(locator)
                    continue
                texts = found.setdefault(locator, [])
                # A continuation joins its piece without a break (decision of 15.11.2026).
                if entry.get("c") and texts:
                    texts[-1] += entry["t"]
                else:
                    texts.append(entry["t"])
            except (KeyError, TypeError, ValueError):
                raise _damaged(target) from None
    return {locator: "\n".join(texts) for locator, texts in found.items()}


def _damaged(path: Path) -> ReadError:
    return ReadError("damaged", f"the cache file {path.name} is damaged; delete it to read the source again.")


def intact(path: Path) -> bool:
    """Whether the file is whole and holds exactly the lines its writer wrote: the gzip checksum, the number of
    lines and their SHA-256 in the end line. Checked in one pass before the first piece is given, so a damaged file
    is read again instead of giving half its pieces (package B1b plan, 15.11.2026). Parsing every line twice would
    cost the warm run more than its limit. A file forged on purpose with a matching digest is not caught: its
    well-formed lines are given as pieces, and only a line that is no piece line is a ReadError when read."""
    digest, count, held = hashlib.sha256(), 0, b""
    try:
        with gzip.open(path, "rb") as handle:
            while block := handle.read(_BLOCK_BYTES):
                data = held + block
                # The last whole line may be the end line: it is held back until the next block.
                last = data.rfind(b"\n")
                start = data.rfind(b"\n", 0, last) + 1 if last >= 0 else 0
                digest.update(data[:start])
                count += data.count(b"\n", 0, start)
                held = data[start:]
        end = json.loads(held)
    except (OSError, EOFError, zlib.error, ValueError):
        return False
    return (held.count(b"\n") == 1 and isinstance(end, dict) and end.get("end") == count
            and end.get("sha256") == digest.hexdigest())


def _loaded(path: Path) -> Iterator[Piece]:
    with gzip.open(path, "rb") as handle:
        while batch := handle.readlines(_BLOCK_BYTES):
            try:
                # One JSON text per batch of lines: a third faster than a line at a time.
                entries = json.loads(b"[" + b",".join(batch) + b"]")
                pieces = [Piece(parse_locator(entry["l"]), entry["t"], tuple(tuple(item) for item in entry["f"]),
                                bool(entry.get("c"))) for entry in entries if "end" not in entry]
            except (KeyError, TypeError, ValueError):
                raise _damaged(path) from None
            yield from pieces


def _written(pieces: Iterator[Piece], target: Path) -> Iterator[Piece]:
    writer = _Writer(target)
    complete = False
    try:
        for piece in pieces:
            writer.add(piece)
            yield piece
        complete = True
    finally:
        # An early close, a read error or a crash: the temporary file goes, nothing is kept.
        writer.close(complete)


class _Writer:
    def __init__(self, target: Path) -> None:
        self.target, self.count, self.digest = target, 0, hashlib.sha256()
        self.temp: Path | None = None
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            handle, name = tempfile.mkstemp(prefix=target.name, suffix=_TEMP_SUFFIX, dir=target.parent)
        except OSError:
            return
        self.temp = Path(name)
        self.raw = os.fdopen(handle, "wb")
        self.out = gzip.GzipFile(fileobj=self.raw, mode="wb", compresslevel=_COMPRESS_LEVEL)

    def add(self, piece: Piece) -> None:
        if self.temp is None:
            return
        try:
            entry = {"l": format_locator(piece.locator), "t": piece.text, "f": [list(item) for item in piece.fields]}
            line = json.dumps(entry | {"c": 1} if piece.continued else entry) + "\n"
        except (LocatorError, TypeError, ValueError):
            # A locator that cannot be written, or a value JSON does not hold: this source is not cached.
            self._drop()
            return
        self._write(line.encode("ascii"))
        self.count += 1

    def _write(self, data: bytes) -> None:
        try:
            self.digest.update(data)
            self.out.write(data)
        except OSError:
            self._drop()

    def close(self, complete: bool) -> None:
        if self.temp is None:
            return
        if not complete:
            self._drop()
            return
        line = json.dumps({"end": self.count, "sha256": self.digest.hexdigest()}) + "\n"
        try:
            self.out.write(line.encode("ascii"))
            self.out.close()
            self.raw.close()
            os.replace(self.temp, self.target)
        except OSError:
            self._drop()

    def _drop(self) -> None:
        # Called only while a temporary file is open.
        for handle in (self.out, self.raw):
            with contextlib.suppress(OSError):
                handle.close()
        with contextlib.suppress(OSError):
            self.temp.unlink(missing_ok=True)
        self.temp = None
