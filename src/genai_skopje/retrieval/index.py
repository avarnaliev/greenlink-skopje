"""The index of one source (package V1, 15.11.2026): one SQLite file with its pieces, an FTS5 index of their text,
their field values and the ID tokens of their text. It is written under a temporary name, `meta` last with
complete=1, and moved into place whole, so a half-built index never looks complete.

A large source (over full_index_max_pieces) keeps its pieces for the scan and the hits, but their text compressed
with zlib and without their fields (the key-like and categorical values are in `vals`), and the file is vacuumed
(owner's decision of 15.11.2026). A lone surrogate, which SQLite cannot store, becomes U+FFFD; a piece whose locator
holds one cannot be cited and is skipped (review, 15.11.2026)."""

import json
import os
import re
import sqlite3
import zlib
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from genai_skopje.locators import LocatorError, format_locator, parse_locator
from genai_skopje.readers import Piece, Scalar
from genai_skopje.readers.jsondoc import scalar_text
from genai_skopje.retrieval.config import RetrievalSettings
from genai_skopje.retrieval.query import id_tokens

if TYPE_CHECKING:
    from genai_skopje.tools.catalogue import WorkbookCatalogue

# Raised when the tables or what goes into them change, so an older index is built again. 2: large sources store
# compressed text and no fields; vals keep the value as written (15.11.2026). 3: workbook catalogue and notes (#683).
INDEX_VERSION = 3
_SCHEMA = """
CREATE TABLE pieces(id INTEGER PRIMARY KEY, locator TEXT NOT NULL, text NOT NULL, fields_json TEXT NOT NULL);
CREATE TABLE vals(field TEXT NOT NULL, value_norm TEXT, value TEXT, piece_id INTEGER NOT NULL);
CREATE TABLE ids(token_norm TEXT NOT NULL, piece_id INTEGER NOT NULL);
CREATE TABLE columns(name TEXT PRIMARY KEY, non_empty INTEGER NOT NULL DEFAULT 0, distinct_values INTEGER NOT NULL
                     DEFAULT 0, key_like INTEGER NOT NULL DEFAULT 0, categorical INTEGER NOT NULL DEFAULT 0);
CREATE TABLE catalogue(data BLOB NOT NULL);
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""
# A number with a fractional part, with a point or a comma.
_DECIMAL = re.compile(r"[+-]?\d+[.,]\d+")
_SURROGATE = re.compile("[\ud800-\udfff]")
_FTS = ("CREATE VIRTUAL TABLE fts USING fts5(text, content='pieces', content_rowid='id', "
        "tokenize='unicode61 remove_diacritics 2')")


class IndexDamaged(Exception):
    """A file that is not a complete index of this version and fingerprint; it is deleted and built again."""


@dataclass(frozen=True)
class ColumnStats:
    name: str
    non_empty: int
    distinct: int
    key_like: bool
    categorical: bool


def value_text(value: Scalar) -> str | None:
    """A field value as the source writes it (as a Key locator cites it), or None when it is empty."""
    if value is None:
        return None
    text = scalar_text(value).strip()
    return text or None


def _clean(text: str) -> str:
    return _SURROGATE.sub("�", text)


def _compress(text: str) -> bytes:
    return zlib.compress(text.encode("utf-8"))


def build_index(pieces: Iterable[Piece], path: Path, settings: RetrievalSettings, *, fingerprint: str = "",
                reader: str = "", catalogue: bytes | Callable[[], bytes | None] | None = None,
                catalogue_problem: str | Callable[[], str | None] | None = None) -> None:
    """Index `pieces` into `path`. An error leaves no file behind, neither the temporary one nor a new `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.unlink(missing_ok=True)
    connection = sqlite3.connect(temporary)
    try:
        # A temporary file: a crash deletes it, so it needs no journal.
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.executescript(_SCHEMA)
        connection.create_function("is_decimal", 1, lambda text: text is not None and bool(_DECIMAL.fullmatch(text)),
                                   deterministic=True)
        connection.create_function("compress", 1, _compress, deterministic=True)
        count, skipped, chars = _insert(connection, pieces, settings)
        full = count <= settings.full_index_max_pieces
        _column_stats(connection, settings)
        if full:
            connection.execute(_FTS)
            connection.execute("INSERT INTO fts(fts) VALUES ('rebuild')")
        else:
            # A large source keeps the values that point at a few pieces, or name a group (package V1 plan).
            connection.execute("DELETE FROM ids")
            connection.execute("DELETE FROM vals WHERE field NOT IN (SELECT name FROM columns WHERE key_like OR "
                               "categorical)")
        # Long values were kept for the counts only.
        connection.execute("DELETE FROM vals WHERE value_norm IS NULL")
        connection.execute("CREATE INDEX vals_value ON vals(value_norm)")
        connection.execute("CREATE INDEX ids_token ON ids(token_norm)")
        blob = catalogue() if callable(catalogue) else catalogue
        if blob is not None:
            connection.execute("INSERT INTO catalogue VALUES (?)", (blob,))
        problem = catalogue_problem() if callable(catalogue_problem) else catalogue_problem
        meta = {"index_version": INDEX_VERSION, "fingerprint": fingerprint, "reader": reader, "full": int(full),
                "pieces": count, "skipped": skipped, "text_chars": chars, "complete": 1}
        if problem:
            meta["catalogue_problem"] = problem
        connection.executemany("INSERT INTO meta VALUES (?, ?)", [(k, str(v)) for k, v in meta.items()])
        connection.commit()
        if not full:
            # The deleted IDs and values leave free pages behind (review, 15.11.2026).
            connection.execute("VACUUM")
        connection.close()
        os.replace(temporary, path)
    except BaseException:
        connection.close()
        temporary.unlink(missing_ok=True)
        raise


def _insert(connection: sqlite3.Connection, pieces: Iterable[Piece],
            settings: RetrievalSettings) -> tuple[int, int, int]:
    """One pass over the pieces: each piece, every non-empty value (a long one without its text, for the counts)
    and, while the source may still get a full index, the ID tokens of its text. Nothing is held in memory. Once the
    source is large, the pieces so far are compressed and lose their fields, and so is every later one.
    (count, skipped, characters of text)."""
    count = skipped = chars = 0
    for piece in pieces:
        # A locator that cannot be written cannot be cited (15.11.2026).
        try:
            locator = format_locator(piece.locator)
        except LocatorError:
            locator = ""
        if not locator or _SURROGATE.search(locator):
            skipped += 1
            continue
        count += 1
        large = count > settings.full_index_max_pieces
        if count == settings.full_index_max_pieces + 1:
            connection.execute("UPDATE pieces SET text = compress(text), fields_json = ''")
        text = _clean(piece.text)
        chars += len(text)
        fields = tuple((_clean(name), _clean(value) if isinstance(value, str) else value)
                       for name, value in piece.fields)
        connection.execute("INSERT INTO pieces VALUES (?, ?, ?, ?)",
                           (count, locator, _compress(text) if large else text,
                            "" if large else json.dumps(fields)))
        for name, value in fields:
            connection.execute("INSERT OR IGNORE INTO columns(name) VALUES (?)", (name,))
            stripped = value_text(value)
            if stripped is not None:
                short = len(stripped) <= settings.value_max_chars
                connection.execute("INSERT INTO vals VALUES (?, ?, ?, ?)",
                                   (name, stripped.casefold() if short else None,
                                    scalar_text(value) if short else None, count))
        if not large:
            connection.executemany("INSERT INTO ids VALUES (?, ?)",
                                   [(token, count) for token in dict.fromkeys(id_tokens(text,
                                                                                         settings.min_word_chars))])
    return count, skipped, chars


def _column_stats(connection: sqlite3.Connection, settings: RetrievalSettings) -> None:
    """Counts each column in SQL, so a large source never sits in memory. A column is key-like when its non-empty
    values are nearly all distinct and mostly not decimals (a measurement is no key), categorical when it has few
    distinct values."""
    counts = connection.execute("SELECT field, COUNT(*), COUNT(DISTINCT value_norm), SUM(is_decimal(value_norm)) "
                                "FROM vals GROUP BY field").fetchall()
    for name, non_empty, distinct, decimals in counts:
        key_like = (distinct >= settings.key_min_distinct_share * non_empty
                    and decimals <= settings.key_max_decimal_share * non_empty)
        connection.execute("UPDATE columns SET non_empty = ?, distinct_values = ?, key_like = ?, categorical = ? "
                           "WHERE name = ?", (non_empty, distinct, key_like,
                                              1 <= distinct <= settings.categorical_max_distinct, name))


class Index:
    """An open, complete index, read only."""

    def __init__(self, path: Path, connection: sqlite3.Connection, meta: dict[str, str],
                 catalogue: "WorkbookCatalogue | None" = None) -> None:
        self.path, self._connection = path, connection
        self.fingerprint, self.reader = meta["fingerprint"], meta["reader"]
        self.full = meta["full"] == "1"
        self.pieces, self.skipped = int(meta["pieces"]), int(meta["skipped"])
        self._chars = int(meta["text_chars"])
        self._catalogue = catalogue
        self.catalogue_problem: str | None = meta.get("catalogue_problem")

    def catalogue(self) -> "WorkbookCatalogue | None":
        """The cached workbook catalogue, or None for a non-workbook index."""
        return self._catalogue

    def close(self) -> None:
        self._connection.close()

    def _text(self, stored: str | bytes) -> str:
        return stored if self.full else zlib.decompress(stored).decode("utf-8")

    def piece(self, piece_id: int) -> Piece:
        """The piece; one of a large source has no fields."""
        locator, text, fields = self._connection.execute(
            "SELECT locator, text, fields_json FROM pieces WHERE id = ?", (piece_id,)).fetchone()
        return Piece(parse_locator(locator), self._text(text),
                     tuple(tuple(pair) for pair in json.loads(fields)) if fields else ())

    def field_value(self, piece_id: int, field: str) -> str | None:
        """The value of a field of a piece as the source writes it, when the index keeps it."""
        row = self._connection.execute("SELECT value FROM vals WHERE piece_id = ? AND field = ? AND value IS NOT NULL "
                                       "LIMIT 1", (piece_id, field)).fetchone()
        return row[0] if row else None

    def bm25(self, match: str | None, limit: int) -> list[int]:
        """The pieces that match an FTS5 query, best first; none without a query or a full index."""
        if match is None or not self.full:
            return []
        rows = self._connection.execute("SELECT rowid FROM fts WHERE fts MATCH ? ORDER BY rank, rowid LIMIT ?",
                                        (match, limit))
        return [row[0] for row in rows]

    def phrase(self, token: str) -> list[int]:
        """The pieces whose text holds `token` as a phrase of words, e.g. 1/T6 as "1" "t6"."""
        if not self.full:
            return []
        rows = self._connection.execute("SELECT rowid FROM fts WHERE fts MATCH ? ORDER BY rowid",
                                        ('"' + token.replace('"', '""') + '"',))
        return [row[0] for row in rows]

    def value_count(self, value_norm: str) -> int:
        return self._connection.execute("SELECT COUNT(DISTINCT piece_id) FROM vals WHERE value_norm = ?",
                                        (value_norm,)).fetchone()[0]

    def value_pieces(self, value_norm: str) -> list[tuple[str, int]]:
        """(field, piece) of every value equal to `value_norm`, folded, in document order."""
        rows = self._connection.execute("SELECT field, piece_id FROM vals WHERE value_norm = ? ORDER BY piece_id, "
                                        "rowid", (value_norm,))
        return [(field, piece_id) for field, piece_id in rows]

    def field_value_count(self, field: str, value_norm: str) -> int:
        return self._connection.execute("SELECT COUNT(DISTINCT piece_id) FROM vals WHERE value_norm = ? AND field = ?",
                                        (value_norm, field)).fetchone()[0]

    def id_pieces(self, token: str) -> list[int]:
        rows = self._connection.execute("SELECT piece_id FROM ids WHERE token_norm = ? ORDER BY piece_id", (token,))
        return [row[0] for row in rows]

    def text_chars(self) -> int:
        return self._chars

    def texts(self) -> Iterator[tuple[int, str]]:
        """(piece, text) of every piece in document order, one row at a time."""
        for piece_id, text in self._connection.execute("SELECT id, text FROM pieces ORDER BY id"):
            yield piece_id, self._text(text)

    def columns(self) -> tuple[ColumnStats, ...]:
        rows = self._connection.execute("SELECT name, non_empty, distinct_values, key_like, categorical FROM columns "
                                        "ORDER BY rowid")
        return tuple(ColumnStats(name, non_empty, distinct, bool(key), bool(categorical))
                     for name, non_empty, distinct, key, categorical in rows)


def open_index(path: Path, fingerprint: str | None = None) -> Index:
    """The complete index at `path`, read only; IndexDamaged when it is not one of this version and fingerprint."""
    # Imported here: tools.catalogue reuses packing.workbook, which loads retrieval before tools (#683, 19.11.2026).
    from genai_skopje.tools.catalogue import decode_workbook_catalogue

    connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    try:
        meta = dict(connection.execute("SELECT key, value FROM meta"))
        row = connection.execute("SELECT data FROM catalogue LIMIT 1").fetchone()
        catalogue = decode_workbook_catalogue(row[0]) if row is not None else None
    except (sqlite3.DatabaseError, ValueError) as error:
        connection.close()
        raise IndexDamaged(f"{path.name} is not an index.") from error
    if (meta.get("complete") != "1" or meta.get("index_version") != str(INDEX_VERSION)
            or (fingerprint is not None and meta.get("fingerprint") != fingerprint)):
        connection.close()
        raise IndexDamaged(f"{path.name} is not a complete index of this version.")
    return Index(path, connection, meta, catalogue)
