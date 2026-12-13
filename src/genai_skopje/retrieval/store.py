"""Where the indexes of the sources are kept (package V1, 15.11.2026).

An index lives at <cache_dir>/retrieval/<sha256>/index-v<INDEX_VERSION>-<fingerprint16>.sqlite: it is shared by
every source ID with that content, and the fingerprint changes with anything that shapes it (the reader and its
version, the reader limits, the index limits and the code that builds it). A complete index is reused without
reading the source again. When the cache cannot be used (no cache folder, a SHA256 that is no path, a locked or
unwritable file) the index is built in a temporary folder that close() removes. A source that cannot be read is a
SourceProblem, remembered for the rest of the process.

A source with descriptions admitted by the question being answered (round 013, 23.11.2026) has an index and a
remembered problem of its own, by the mark of what it admitted, built in the temporary folder only: a question that
did not admit them never sees them (decision O1 of 23.11.2026). A source no reader supports is then read for its
descriptions alone, by the reader named "described".
"""

import hashlib
import json
import re
import shutil
import sqlite3
import tempfile
import time
from collections.abc import Iterable, Iterator
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path

from genai_skopje.config import ReaderSettings
from genai_skopje.dataset import DataError, Source
from genai_skopje.readers import Piece, ReaderSpec, ReadError
from genai_skopje.readers.dispatch import source_input
from genai_skopje.readers.ocrengine import ocr_ready
from genai_skopje.retrieval.config import RetrievalSettings
from genai_skopje.retrieval.index import INDEX_VERSION, Index, IndexDamaged, build_index, open_index
from genai_skopje.retrieval.read import reader_of, record_array, source_pieces
from genai_skopje.tools.config import ToolSettings
from genai_skopje.tools.contract import SourceCatalogue
from genai_skopje.vision.hooks import DESCRIBED
from genai_skopje.vision.view import mark as description_mark

CACHE_FOLDER = "retrieval"
# A source that cannot be opened as its manifest says (path, size or SHA256), next to the reader's error kinds.
SOURCE_ERROR = "source"
# A non-ReadError failure while building a workbook's structural catalogue is isolated from its retrieval index.
CATALOGUE_ERROR = "catalogue"
_SHA256 = re.compile(r"[0-9a-f]{64}")
# What else decides the content of an index; the SHA256 of the readers' hash blocks does not.
_INDEX_SETTINGS = ("full_index_max_pieces", "value_max_chars", "min_word_chars", "key_min_distinct_share",
                   "key_max_decimal_share", "categorical_max_distinct")
_CATALOGUE_SETTINGS = ("catalogue_note_chars", "catalogue_max_sheets", "catalogue_max_block_rows",
                       "catalogue_title_rows", "catalogue_title_max_chars", "catalogue_label_max_chars",
                       "catalogue_max_markers", "header_max_rows", "header_group_max_chars",
                       "row_label_max_columns", "header_min_fill_share", "header_min_text_share",
                       "header_repeat_min_share", "header_repeat_max_kinds", "header_scan_max_rows",
                       "header_min_columns", "sheet_max_cells", "sheet_max_merges")
_WORKBOOK_READERS = ("xlsx", "ods")
_PACKAGE = Path(__file__).resolve().parents[1]
# The code that shapes an index; the readers with any later subpackage (review, 15.11.2026).
_CODE = ("readers/**/*.py", "locators.py", "sheets.py", "packing/workbook.py", "packing/shapes.py",
         "tools/catalogue.py", "tools/contract.py", "retrieval/index.py", "retrieval/query.py", "retrieval/read.py")
_INDEX_FILES = "index-v*-*.sqlite"


@dataclass(frozen=True)
class SourceProblem:
    source_id: str
    # One of the readers' error kinds, or SOURCE_ERROR.
    kind: str


def code_files() -> list[Path]:
    return sorted({path for pattern in _CODE for path in _PACKAGE.glob(pattern) if path.is_file()})


@cache
def code_hash() -> str:
    digest = hashlib.sha256()
    for path in code_files():
        digest.update(path.relative_to(_PACKAGE).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def fingerprint(spec: ReaderSpec, readers: ReaderSettings, settings: RetrievalSettings, tools: ToolSettings) -> str:
    shaping = {"reader": spec.name, "version": spec.version,
               "readers": {k: v for k, v in asdict(readers).items() if k not in ("hash_block_bytes", "ocr_models_dir")},
               "index": {k: getattr(settings, k) for k in _INDEX_SETTINGS},
               "catalogue": {k: getattr(tools, k) for k in _CATALOGUE_SETTINGS},
               "code": code_hash(), "ocr": ocr_ready(readers)}
    return hashlib.sha256(json.dumps(shaping, sort_keys=True).encode()).hexdigest()


def _safe_tap(pieces: Iterable[Piece], builder: list[object], problem: list[str | None]) -> Iterator[Piece]:
    for piece in pieces:
        if builder:
            try:
                builder[0].add_piece(piece)
            except Exception:
                problem[0] = CATALOGUE_ERROR
                builder.clear()
        yield piece


class IndexStore:
    def __init__(self, data_dir: Path, reader_settings: ReaderSettings, settings: RetrievalSettings,
                 cache_dir: Path | None, tool_settings: ToolSettings) -> None:
        self.data_dir, self.reader_settings, self.settings, self.cache_dir, self.tool_settings = (
            data_dir, reader_settings, settings, cache_dir, tool_settings)
        self.builds = 0
        self.build_seconds: list[float] = []
        self._open: dict[tuple[str, str, str], Index] = {}
        self._problems: dict[tuple[str, str], SourceProblem] = {}
        self._temporary: Path | None = None
        self._arrays: dict[str, tuple[str, ...] | None] = {}

    def __enter__(self) -> "IndexStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def get(self, source: Source) -> Index | SourceProblem:
        """The index of a source, built when needed, or why the source cannot be read."""
        described = description_mark(source.sha256)
        if (source.source_id, described) in self._problems:
            return self._problems[(source.source_id, described)]
        try:
            spec = self._reader(source, described)
            mark = fingerprint(spec, self.reader_settings, self.settings, self.tool_settings)
            key = (source.sha256, mark, described)
            if key not in self._open:
                self._open[key] = ((None if described else self._cached(source, spec, mark))
                                   or self._in_temporary(source, spec, mark))
            return self._open[key]
        except ReadError as error:
            return self._problem(source, error.kind, described)
        except (DataError, OSError):
            return self._problem(source, SOURCE_ERROR, described)

    def _reader(self, source: Source, described: str) -> ReaderSpec:
        try:
            return reader_of(self.data_dir, source, self.reader_settings)
        except ReadError as error:
            if error.kind != "unsupported" or not described:
                raise
            return DESCRIBED

    def catalogue(self, source: Source, alias: str) -> SourceCatalogue:
        """The source's structural catalogue, built at index time and reused from the index cache."""
        # Imported here: tools.catalogue reuses packing.workbook, which loads retrieval (#683, 19.11.2026).
        from genai_skopje.tools.catalogue import to_source_catalogue

        found = self.get(source)
        if isinstance(found, SourceProblem):
            return SourceCatalogue(alias, source.source_id, source.original_file, "unreadable", problem=found.kind)
        if found.catalogue_problem is not None:
            return SourceCatalogue(alias, source.source_id, source.original_file, "unreadable",
                                   problem=found.catalogue_problem)
        if found.reader in _WORKBOOK_READERS and (workbook := found.catalogue()) is not None:
            return to_source_catalogue(alias, source, workbook)
        return SourceCatalogue(alias, source.source_id, source.original_file, "text")

    def close(self) -> None:
        for index in self._open.values():
            index.close()
        self._open.clear()
        if self._temporary is not None:
            shutil.rmtree(self._temporary)
            self._temporary = None

    def _problem(self, source: Source, kind: str, described: str) -> SourceProblem:
        problem = self._problems[(source.source_id, described)] = SourceProblem(source.source_id, kind)
        return problem

    def _cached(self, source: Source, spec: ReaderSpec, mark: str) -> Index | None:
        # The SHA256 becomes a folder name only when it is one (package V1 plan, 15.11.2026).
        if self.cache_dir is None or not _SHA256.fullmatch(source.sha256):
            return None
        path = self.cache_dir / CACHE_FOLDER / source.sha256 / f"index-v{INDEX_VERSION}-{mark[:16]}.sqlite"
        if path.is_file():
            try:
                return open_index(path, mark)
            except IndexDamaged:
                try:
                    path.unlink()
                except OSError:
                    return None
        try:
            self._build(source, spec, mark, path)
        except (OSError, sqlite3.Error):
            # A locked or unwritable cache; the source is read again into a temporary index.
            return None
        self._drop_older(path)
        return open_index(path, mark)

    def _drop_older(self, path: Path) -> None:
        """Deletes the other indexes of the same content, built by other code or settings, in its own folder of the
        cache only; one in use stays (owner's decision of 15.11.2026)."""
        in_use = {index.path for index in self._open.values()}
        # `path` is <cache_dir>/retrieval/<sha256>/..., so its own folder is the only one looked into.
        for older in path.parent.glob(_INDEX_FILES):
            if older != path and older not in in_use:
                try:
                    older.unlink()
                except OSError:
                    continue

    def record_array(self, source: Source) -> tuple[str, ...] | None:
        """The pointer of the one outermost array of records of a JSON source, or None; once per source."""
        if source.source_id not in self._arrays:
            try:
                self._arrays[source.source_id] = record_array(self.data_dir, source, self.reader_settings)
            except DataError:
                self._arrays[source.source_id] = None
        return self._arrays[source.source_id]

    def _in_temporary(self, source: Source, spec: ReaderSpec, mark: str) -> Index:
        if self._temporary is None:
            self._temporary = Path(tempfile.mkdtemp(prefix="genai-skopje-retrieval-"))
        path = self._temporary / f"{len(self._open)}-{mark[:16]}.sqlite"
        self._build(source, spec, mark, path)
        return open_index(path, mark)

    def _build(self, source: Source, spec: ReaderSpec, mark: str, path: Path) -> None:
        start = time.perf_counter()
        pieces = source_pieces(self.data_dir, source, self.reader_settings, self.cache_dir)
        if spec.name in _WORKBOOK_READERS:
            from genai_skopje.tools.catalogue import WorkbookCollector, encode_workbook_catalogue, workbook_meta

            problem: list[str | None] = [None]
            builder: list[object] = []
            try:
                inp = source_input(self.data_dir, source, self.reader_settings, self.cache_dir)
                names, merges = workbook_meta(
                    inp, self.reader_settings, max_merges=self.tool_settings.sheet_max_merges)
                builder.append(WorkbookCollector(self.tool_settings, merges=merges, sheet_names=names))
            except ReadError:
                raise
            except Exception:
                problem[0] = CATALOGUE_ERROR

            def encode_catalogue() -> bytes | None:
                if not builder:
                    return None
                try:
                    return encode_workbook_catalogue(builder[0].finish())
                except Exception:
                    problem[0] = CATALOGUE_ERROR
                    return None

            build_index(_safe_tap(pieces, builder, problem), path, self.settings, fingerprint=mark,
                        reader=spec.name, catalogue=encode_catalogue, catalogue_problem=lambda: problem[0])
        else:
            build_index(pieces, path, self.settings, fingerprint=mark, reader=spec.name)
        self.builds += 1
        self.build_seconds.append(time.perf_counter() - start)
