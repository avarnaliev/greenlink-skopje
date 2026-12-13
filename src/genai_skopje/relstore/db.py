"""Read-only SQLite connection, strict query timeout guard, and runtime schema discovery for relstore.

Discovers entity tables, link/relation tables, and metadata key-value tables solely from `sqlite_master`,
`PRAGMA table_info`, `PRAGMA foreign_key_list`, and sampled value domains — never hardcoding table or column names.
Rejects OGC GeoPackage files cleanly before or during inspection.
"""

import json
import sqlite3
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

_SQLITE_MAGIC = b"SQLite format 3\x00"
_GPKG_APP_IDS = (b"GPKG", b"GP10")
_SQLITE_EXTS = frozenset({".sqlite", ".sqlite3", ".db"})
_GPKG_EXT = ".gpkg"
_SHADOW_SUFFIXES = ("rowid", "node", "parent", "data", "idx", "content", "docsize", "config", "segdir", "segments",
                    "stat")
_PROGRESS_INTERVAL = 5000
_SAMPLE_ROWS = 40
_META_MAX_ROWS = 500
_START_HINTS = ("start", "from", "src", "source", "parent", "origin", "out")
_END_HINTS = ("end", "to", "dst", "dest", "target", "child", "in")


class StoreError(Exception):
    """Unreadable, corrupt, oversized, or non-matching SQLite store."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class QueryTimeoutError(StoreError):
    """Raised when an SQLite query exceeds its time or step budget."""

    def __init__(self) -> None:
        super().__init__("query_timeout")


@dataclass(frozen=True)
class EntityTableSchema:
    table: str
    pk_col: str
    ext_id_col: str | None
    labels_col: str
    props_col: str
    all_cols: tuple[str, ...]


@dataclass(frozen=True)
class LinkTableSchema:
    table: str
    pk_col: str
    start_col: str
    end_col: str
    rel_type_col: str
    props_col: str | None
    all_cols: tuple[str, ...]


@dataclass(frozen=True)
class MetaTableSchema:
    table: str
    key_col: str
    val_col: str


@dataclass(frozen=True)
class DbSchema:
    entity: EntityTableSchema
    link: LinkTableSchema | None
    meta: MetaTableSchema | None
    user_tables: tuple[str, ...]


def quote_ident(name: str) -> str:
    """Safely double-quotes an SQLite identifier that came from inspected schema metadata."""
    return '"' + name.replace('"', '""') + '"'


def is_candidate_sqlite_file(path: Path, max_bytes: int) -> bool:
    """Fast header check before opening SQLite: accepts plain SQLite 3 files and rejects GeoPackages."""
    suffix = path.suffix.lower()
    if suffix == _GPKG_EXT or suffix not in _SQLITE_EXTS:
        return False
    if not path.is_file():
        return False
    size = path.stat().st_size
    if size < 100 or size > max_bytes:
        return False
    with path.open("rb") as fh:
        head = fh.read(100)
    if len(head) < 72 or not head.startswith(_SQLITE_MAGIC):
        return False
    if head[68:72] in _GPKG_APP_IDS:
        return False
    return True


def open_readonly(path: Path, max_bytes: int) -> sqlite3.Connection:
    """Opens `path` strictly read-only with defensive SQLite PRAGMAs; raises StoreError on invalid/GeoPackage files."""
    if not path.is_file():
        raise StoreError("missing_db")
    if path.suffix.lower() == _GPKG_EXT:
        raise StoreError("geopackage")
    size = path.stat().st_size
    if size > max_bytes:
        raise StoreError("db_too_large")
    if size < 100:
        raise StoreError("not_sqlite")
    with path.open("rb") as fh:
        head = fh.read(100)
    if len(head) < 72 or not head.startswith(_SQLITE_MAGIC):
        raise StoreError("not_sqlite")
    if head[68:72] in _GPKG_APP_IDS:
        raise StoreError("geopackage")
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)
    try:
        conn.setconfig(sqlite3.SQLITE_DBCONFIG_DEFENSIVE, True)
        conn.execute("PRAGMA mmap_size = 0")
        conn.execute("PRAGMA query_only = ON")
        conn.execute("PRAGMA trusted_schema = OFF")
    except sqlite3.Error as exc:
        conn.close()
        raise StoreError("sqlite_init_error") from exc
    return conn


@contextmanager
def query_timeout(conn: sqlite3.Connection, timeout_ms: int) -> Iterator[None]:
    """Enforces a strict wall-clock timeout via SQLite's progress handler; aborts and raises QueryTimeoutError."""
    deadline = time.monotonic() + max(1, timeout_ms) / 1000.0
    timed_out = False

    def _check() -> int:
        nonlocal timed_out
        if time.monotonic() >= deadline:
            timed_out = True
            return 1
        return 0

    conn.set_progress_handler(_check, _PROGRESS_INTERVAL)
    try:
        yield
    except sqlite3.OperationalError as exc:
        if timed_out or "interrupted" in str(exc).lower():
            raise QueryTimeoutError() from exc
        raise
    finally:
        conn.set_progress_handler(None, 0)


def _list_user_tables(conn: sqlite3.Connection, max_tables: int) -> list[str]:
    rows = conn.execute("SELECT name, sql FROM sqlite_master WHERE type = 'table' ORDER BY rowid").fetchall()
    all_names: list[str] = []
    vtabs: set[str] = set()
    for name, sql in rows:
        if not isinstance(name, str):
            continue
        folded = name.casefold()
        if folded == "gpkg_contents":
            raise StoreError("geopackage")
        all_names.append(name)
        if isinstance(sql, str) and sql.lstrip().upper().startswith("CREATE VIRTUAL TABLE"):
            vtabs.add(folded)
    user_tables: list[str] = []
    for name in all_names:
        folded = name.casefold()
        if (folded.startswith("sqlite_") or folded in vtabs
                or any(folded == f"{vt}_{s}" for vt in vtabs for s in _SHADOW_SUFFIXES)):
            continue
        if len(user_tables) >= max_tables:
            raise StoreError("too_many_tables")
        user_tables.append(name)
    return user_tables


def _parse_json_kind(val: object) -> str:
    if not isinstance(val, str):
        return "other"
    text = val.strip()
    if not text:
        return "empty"
    if text[0] == "[" and text[-1] == "]":
        try:
            obj = json.loads(text)
        except (ValueError, RecursionError):
            return "text"
        if isinstance(obj, list) and all(isinstance(x, str) and x.strip() and len(x) <= 80 for x in obj):
            return "json_str_list"
        return "json_list"
    if text[0] == "{" and text[-1] == "}":
        try:
            obj = json.loads(text)
        except (ValueError, RecursionError):
            return "text"
        if isinstance(obj, dict):
            return "json_obj"
    return "text"


def _col_samples(conn: sqlite3.Connection, table: str, cols: Sequence[str]) -> dict[str, list[object]]:
    quoted_cols = ", ".join(quote_ident(c) for c in cols)
    rows = conn.execute(f"SELECT {quoted_cols} FROM {quote_ident(table)} LIMIT ?", (_SAMPLE_ROWS,)).fetchall()
    out: dict[str, list[object]] = {c: [] for c in cols}
    for row in rows:
        for col, val in zip(cols, row):
            out[col].append(val)
    return out


def _col_json_profile(values: Sequence[object]) -> str:
    non_null = [v for v in values if v is not None]
    if not non_null:
        return "empty"
    kinds = [_parse_json_kind(v) for v in non_null]
    total = len(kinds)
    if sum(1 for k in kinds if k == "json_str_list") / total >= 0.8:
        return "json_str_list"
    if sum(1 for k in kinds if k == "json_obj") / total >= 0.8:
        return "json_obj"
    if all(isinstance(v, str) for v in non_null):
        return "text"
    return "other"


def _direction_score(col_name: str, hints: tuple[str, ...]) -> int:
    tokens = [tok for tok in col_name.lower().replace("-", "_").split("_") if tok]
    score = 0
    for hint in hints:
        if hint in tokens:
            score += 2
        elif col_name.lower().startswith(hint) or col_name.lower().endswith(hint):
            score += 1
    return score


def _values_match_pk(conn: sqlite3.Connection, entity_table: str, entity_pk: str, values: Sequence[object]) -> bool:
    sample = [v for v in values if v is not None][:10]
    if not sample:
        return False
    hits = 0
    sql = f"SELECT 1 FROM {quote_ident(entity_table)} WHERE {quote_ident(entity_pk)} = ? LIMIT 1"
    for val in sample:
        if conn.execute(sql, (val,)).fetchone() is not None:
            hits += 1
    return hits / len(sample) >= 0.5


def _indexed_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    """Returns columns covered by any explicit or UNIQUE index on `table` via PRAGMA index_list / index_info."""
    indexed: set[str] = set()
    for idx_row in conn.execute(f"PRAGMA index_list({quote_ident(table)})").fetchall():
        idx_name = idx_row[1]
        if not isinstance(idx_name, str) or not idx_name:
            continue
        for col_row in conn.execute(f"PRAGMA index_info({quote_ident(idx_name)})").fetchall():
            if isinstance(col_row[2], str):
                indexed.add(col_row[2])
    return indexed


def discover_schema(conn: sqlite3.Connection, *, max_tables: int = 32, timeout_ms: int = 5000) -> DbSchema:
    """Inspects `conn` to discover entity, link, and metadata tables strictly from schema, indexes, FKs, and samples."""
    with query_timeout(conn, timeout_ms):
        tables = _list_user_tables(conn, max_tables)
        if not tables:
            raise StoreError("no_user_tables")
        table_info: dict[str, tuple[list[str], list[str], list[tuple], set[str]]] = {}
        samples: dict[str, dict[str, list[object]]] = {}
        profiles: dict[str, dict[str, str]] = {}
        for tbl in tables:
            info_rows = conn.execute(f"PRAGMA table_info({quote_ident(tbl)})").fetchall()
            cols = [r[1] for r in info_rows if isinstance(r[1], str)]
            pks = [r[1] for r in info_rows if r[5] and isinstance(r[1], str)]
            fks = conn.execute(f"PRAGMA foreign_key_list({quote_ident(tbl)})").fetchall()
            idx_cols = _indexed_columns(conn, tbl)
            if not cols:
                continue
            table_info[tbl] = (cols, pks, fks, idx_cols)
            samp = _col_samples(conn, tbl, cols)
            samples[tbl] = samp
            profiles[tbl] = {c: _col_json_profile(samp[c]) for c in cols}

        # 1. Discover entity table(s): single PK, one JSON string-list column (labels), one JSON object column (props).
        entity_cands: list[EntityTableSchema] = []
        for tbl, (cols, pks, _, idx_cols) in table_info.items():
            if len(pks) != 1:
                continue
            pk_col = pks[0]
            prof = profiles[tbl]
            list_cols = [c for c in cols if c != pk_col and prof[c] == "json_str_list"]
            obj_cols = [c for c in cols if c != pk_col and prof[c] == "json_obj"]
            if len(list_cols) != 1 or len(obj_cols) != 1:
                continue
            labels_col, props_col = list_cols[0], obj_cols[0]
            other_text = [c for c in cols if c not in (pk_col, labels_col, props_col) and prof[c] in ("text", "empty")]
            indexed_ext = [c for c in other_text if c in idx_cols]
            if len(indexed_ext) == 1:
                ext_id_col: str | None = indexed_ext[0]
            elif len(other_text) == 1:
                ext_id_col = other_text[0]
            else:
                ext_id_col = None
            entity_cands.append(EntityTableSchema(tbl, pk_col, ext_id_col, labels_col, props_col, tuple(cols)))

        if len(entity_cands) != 1:
            raise StoreError("no_entity_table" if not entity_cands else "ambiguous_entity_table")
        entity = entity_cands[0]

        # 2. Discover link table(s): references entity PK in 2 columns (explicit FKs first, else PK value overlap) + rel col.
        link_cands: list[LinkTableSchema] = []
        for tbl, (cols, pks, fks, idx_cols) in table_info.items():
            if tbl == entity.table or len(pks) != 1:
                continue
            pk_col = pks[0]
            prof = profiles[tbl]
            fk_to_entity = [
                fk[3] for fk in fks
                if isinstance(fk[2], str) and fk[2].casefold() == entity.table.casefold() and isinstance(fk[3], str)
            ]
            fk_unique = list(dict.fromkeys(c for c in fk_to_entity if c != pk_col))
            if len(fk_unique) == 2:
                ref_cols = fk_unique
            else:
                ref_cols = []
                for c in cols:
                    if c == pk_col or prof[c] in ("json_obj", "json_str_list"):
                        continue
                    if c in fk_unique or _values_match_pk(conn, entity.table, entity.pk_col, samples[tbl][c]):
                        ref_cols.append(c)
            if len(ref_cols) != 2:
                continue
            c0, c1 = ref_cols[0], ref_cols[1]
            s0 = _direction_score(c0, _START_HINTS) - _direction_score(c0, _END_HINTS)
            s1 = _direction_score(c1, _START_HINTS) - _direction_score(c1, _END_HINTS)
            start_col, end_col = (c1, c0) if s1 > s0 else (c0, c1)
            obj_cols = [c for c in cols if c not in (pk_col, start_col, end_col) and prof[c] == "json_obj"]
            props_col = obj_cols[0] if len(obj_cols) == 1 else None
            rel_cols = [c for c in cols if c not in (pk_col, start_col, end_col, props_col) and prof[c] == "text"]
            indexed_rel = [c for c in rel_cols if c in idx_cols]
            if len(indexed_rel) == 1:
                rel_col = indexed_rel[0]
            elif len(rel_cols) == 1:
                rel_col = rel_cols[0]
            else:
                continue
            link_cands.append(LinkTableSchema(tbl, pk_col, start_col, end_col, rel_col, props_col, tuple(cols)))

        if len(link_cands) > 1:
            raise StoreError("ambiguous_link_table")
        link = link_cands[0] if link_cands else None

        # 3. Discover optional metadata key-value table (2 columns, PK + value, small row count).
        meta: MetaTableSchema | None = None
        for tbl, (cols, pks, _, _) in table_info.items():
            if tbl == entity.table or (link is not None and tbl == link.table):
                continue
            if len(cols) == 2 and len(pks) == 1:
                cnt = conn.execute(f"SELECT count(*) FROM {quote_ident(tbl)}").fetchone()[0]
                if 0 < cnt <= _META_MAX_ROWS:
                    key_col = pks[0]
                    val_col = cols[1] if cols[0] == key_col else cols[0]
                    meta = MetaTableSchema(tbl, key_col, val_col)
                    break

        return DbSchema(entity=entity, link=link, meta=meta, user_tables=tuple(tables))
