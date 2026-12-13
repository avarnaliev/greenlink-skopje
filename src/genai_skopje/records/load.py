"""The files of a question for the record family: record tables (JSON arrays of flat objects, or a datastore reply that
holds one), metadata objects (any other JSON object) and text documents (Markdown or plain text). A question with a
file of any other kind, or with no record table, is not of this family."""

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePath

from genai_skopje.dataset import DataError, Question, Source
from genai_skopje.families.provider import NotRecognized
from genai_skopje.sources import source_path, verify_sha256

JSON_SUFFIXES = (".json",)
TEXT_SUFFIXES = (".md", ".txt")
# Codes of NotRecognized.
NO_TABLE = "records_no_table"
OTHER_FILES = "records_other_files"
TOO_LARGE = "records_too_large"
UNREADABLE = "records_unreadable"
# The keys under which a datastore reply holds its record array.
_RECORD_KEYS = ("records",)
_REPLY_KEYS = ("result",)
_NAME_PARTS = re.compile(r"[^\W_]+")

Record = Mapping[str, object]


@dataclass(frozen=True)
class Table:
    """One record table: the records in file order, the JSON pointer of the array (() for a top-level array) and the
    fields in the order they first appear."""
    source: Source
    name: str
    records: tuple[Record, ...]
    pointer: tuple[str, ...] = ()
    fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class Meta:
    """A metadata object: its scalar entries by JSON pointer (\"result/updated\"), in file order."""
    source: Source
    name: str
    entries: tuple[tuple[tuple[str, ...], object], ...]


@dataclass(frozen=True)
class Doc:
    source: Source
    name: str
    lines: tuple[str, ...]


@dataclass(frozen=True)
class Files:
    tables: tuple[Table, ...]
    metas: tuple[Meta, ...] = ()
    docs: tuple[Doc, ...] = ()
    by_id: Mapping[str, Source] = field(default_factory=dict)

    def table(self, name: str) -> Table | None:
        return next((item for item in self.tables if item.name == name), None)

    def metas_of(self, table: Table) -> list[Meta]:
        """The metadata objects whose name starts with the table's name as a whole word (\"T_metadata\" for \"T\")."""
        return [meta for meta in self.metas
                if _NAME_PARTS.findall(meta.name.lower())[:len(_NAME_PARTS.findall(table.name.lower()))]
                == _NAME_PARTS.findall(table.name.lower())]


def stem(source: Source) -> str:
    return PurePath(source.original_file or source.file).stem


def _records_of(document: object) -> tuple[tuple[Record, ...], tuple[str, ...]] | None:
    """The record array of a document and its pointer, None when it holds none."""
    if isinstance(document, list):
        if document and all(isinstance(item, dict) for item in document):
            return tuple(document), ()
        return None
    if not isinstance(document, dict):
        return None
    for key in _RECORD_KEYS:
        found = _records_of(document.get(key)) if isinstance(document.get(key), list) else None
        if found is not None:
            return found[0], (key,)
    for key in _REPLY_KEYS:
        inner = document.get(key)
        if isinstance(inner, dict):
            found = _records_of({name: inner[name] for name in _RECORD_KEYS if name in inner})
            if found is not None:
                return found[0], (key, *found[1])
    return None


def _scalars(node: object, prefix: tuple[str, ...] = ()) -> list[tuple[tuple[str, ...], object]]:
    """The scalar entries of an object, depth first, objects only (an array is left out: its items are not entries)."""
    found: list[tuple[tuple[str, ...], object]] = []
    if isinstance(node, dict):
        for key, value in node.items():
            if isinstance(value, dict):
                found.extend(_scalars(value, (*prefix, str(key))))
            elif not isinstance(value, list):
                found.append(((*prefix, str(key)), value))
    return found


def _field_order(records: Sequence[Record]) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for record in records:
        for key in record:
            seen.setdefault(str(key), None)
    return tuple(seen)


def _is_geojson(document: object) -> bool:
    return isinstance(document, dict) and isinstance(document.get("type"), str) and (
        "features" in document or "geometry" in document or "coordinates" in document)


def load_files(question: Question, sources: Mapping[str, Source], data_dir: Path, *, max_bytes: int,
               doc_max_chars: int, hash_block_bytes: int, cache_dir: Path | None = None,
               flat_check_records: int = 50) -> Files:
    """The tables, metadata and documents of a question; NotRecognized when it is not of this family."""
    tables: list[Table] = []
    metas: list[Meta] = []
    docs: list[Doc] = []
    by_id: dict[str, Source] = {}
    for source_id in question.source_ids:
        source = sources.get(source_id)
        if source is None:
            raise NotRecognized(UNREADABLE)
        suffix = PurePath(source.original_file or source.file).suffix.lower()
        if suffix not in JSON_SUFFIXES + TEXT_SUFFIXES:
            raise NotRecognized(OTHER_FILES)
        if source.bytes > max_bytes:
            raise NotRecognized(TOO_LARGE)
        try:
            path = source_path(data_dir, source)
            verify_sha256(path, source, hash_block_bytes, cache_dir)
            raw = path.read_bytes()
        except (DataError, OSError) as error:
            raise NotRecognized(UNREADABLE) from error
        by_id[source_id] = source
        name = stem(source)
        if suffix in TEXT_SUFFIXES:
            text = raw.decode("utf-8", errors="replace").lstrip("\ufeff")[:doc_max_chars]
            docs.append(Doc(source, name, tuple(text.splitlines())))
            continue
        try:
            document = json.loads(raw.decode("utf-8-sig"))
        except (UnicodeDecodeError, ValueError, RecursionError) as error:
            raise NotRecognized(UNREADABLE) from error
        if _is_geojson(document):
            raise NotRecognized(OTHER_FILES)
        found = _records_of(document)
        if found is not None and all(not isinstance(value, (dict, list)) for record in found[0][:flat_check_records]
                                     for value in record.values()):
            tables.append(Table(source, name, found[0], found[1], _field_order(found[0])))
        elif isinstance(document, dict):
            metas.append(Meta(source, name, tuple(_scalars(document))))
        else:
            raise NotRecognized(OTHER_FILES)
    if not tables:
        raise NotRecognized(NO_TABLE)
    return Files(tuple(tables), tuple(metas), tuple(docs), by_id)
