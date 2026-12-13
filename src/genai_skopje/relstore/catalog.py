"""Single-pass read-only store catalog, companion document loader, and derived cache index for relstore.

Never modifies any source file. Derived catalog summaries and entity-lookup indexes are stored strictly inside
`cache_dir` (keyed by source SHA-256 and catalog version) using atomic PID-scoped temp files, or in memory when
`cache_dir` is omitted.
"""

import json
import math
import os
import re
import sqlite3
import uuid
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from genai_skopje.dataset import Question, Source
from genai_skopje.relstore.db import (
    DbSchema,
    EntityTableSchema,
    LinkTableSchema,
    MetaTableSchema,
    StoreError,
    discover_schema,
    is_candidate_sqlite_file,
    open_readonly,
    query_timeout,
    quote_ident,
)
from genai_skopje.relstore.geometry import VerifiedMetricCrs, extract_epsg_codes, resolve_verified_crs, safe_float

_CATALOG_VERSION = 2
_DOC_EXTS = frozenset({".md", ".txt", ".json"})
_EXT_TYPE_NUM_RE = re.compile(r"([a-z][a-z0-9_-]{1,24})[:/](\d{1,12})$", re.IGNORECASE)
_TOP_VALUES_CAP = 40
_HIGH_CARD_MARKER = 200
_MAX_INDEXED_TEXT_LEN = 80
_CACHE_SIZE = 4
_MEM_CACHE: dict[tuple, "LoadedStore"] = {}


@dataclass(frozen=True)
class NumericStats:
    count: int
    missing: int
    total: float
    minimum: float
    maximum: float


@dataclass(frozen=True)
class LabelCatalog:
    label: str
    count: int
    prop_counts: Mapping[str, int]
    numeric: Mapping[str, NumericStats]
    categorical: Mapping[str, Mapping[str, int]]
    date_keys: tuple[str, ...]


@dataclass(frozen=True)
class RelCatalog:
    rel_type: str
    edge_count: int
    distinct_starts: int
    distinct_ends: int
    start_labels: Mapping[str, int]
    end_labels: Mapping[str, int]


@dataclass(frozen=True)
class DocInfo:
    source: Source
    text: str
    json_data: object | None


@dataclass(frozen=True)
class StoreCatalog:
    schema: DbSchema
    total_entities: int
    total_links: int
    labels: Mapping[str, LabelCatalog]
    rels: Mapping[str, RelCatalog]
    metadata: Mapping[str, object]
    crs_texts: tuple[str, ...]


@dataclass(frozen=True)
class EntityRecord:
    pk: str
    ext_id: str | None
    labels: tuple[str, ...]
    props: Mapping[str, object]


def extract_bbox(props: Mapping[str, object]) -> tuple[float, float, float, float] | None:
    """Extracts a 2D (x0, y0, x1, y1) axis-aligned bounding envelope purely from numeric value structure."""
    for val in props.values():
        if isinstance(val, list) and len(val) == 4:
            nums = [safe_float(x) for x in val]
            if all(n is not None for n in nums):
                x0, y0, x1, y1 = nums  # type: ignore[misc]
                if x0 is not None and y0 is not None and x1 is not None and y1 is not None:
                    if x0 <= x1 and y0 <= y1:
                        return (x0, y0, x1, y1)
    # Also allow an explicit cardinal-bounds numeric mapping (west/south/east/north)
    w = safe_float(props.get("west"))
    s = safe_float(props.get("south"))
    e = safe_float(props.get("east"))
    n = safe_float(props.get("north"))
    if w is not None and s is not None and e is not None and n is not None and w <= e and s <= n:
        return (w, s, e, n)
    return None


def extract_point(props: Mapping[str, object]) -> tuple[float, float] | None:
    """Extracts a 2D planar point (x, y) purely from GeoJSON-style coordinate arrays or paired *_x/*_y keys."""
    for val in props.values():
        if isinstance(val, dict) and isinstance(val.get("coordinates"), list) and len(val["coordinates"]) >= 2:
            px = safe_float(val["coordinates"][0])
            py = safe_float(val["coordinates"][1])
            if px is not None and py is not None:
                return (px, py)
    lower_map = {k.lower(): k for k in props}
    for k_low, orig_x in lower_map.items():
        if k_low.endswith("_x") and len(k_low) > 2:
            prefix = k_low[:-2]
            if "min" in prefix or "max" in prefix:
                continue
            orig_y = lower_map.get(f"{prefix}_y")
            if orig_y is not None:
                px = safe_float(props[orig_x])
                py = safe_float(props[orig_y])
                if px is not None and py is not None:
                    return (px, py)
    for kx, ky in (("x", "y"), ("easting", "northing")):
        if kx in lower_map and ky in lower_map:
            px = safe_float(props[lower_map[kx]])
            py = safe_float(props[lower_map[ky]])
            if px is not None and py is not None:
                return (px, py)
    return None


def flatten_props(props: Mapping[str, object]) -> dict[str, object]:
    """Returns a flat dict merging top-level scalar properties and any embedded JSON-object string values."""
    flat: dict[str, object] = {}
    nested_maps: list[dict[str, object]] = []
    for key, val in props.items():
        if isinstance(val, str):
            text = val.strip()
            if text.startswith("{") and text.endswith("}") and len(text) <= 32768:
                try:
                    parsed = json.loads(text)
                except (ValueError, RecursionError):
                    parsed = None
                if isinstance(parsed, dict) and parsed and all(
                    not isinstance(v, (dict, list)) for v in parsed.values()
                ):
                    nested_maps.append(parsed)
                    continue
        if not isinstance(val, (dict, list)):
            flat[key] = val
    for nmap in nested_maps:
        for k, v in nmap.items():
            if k not in flat:
                flat[k] = v
    return flat


def parse_coord_sequence_3d(val: object) -> list[tuple[float, float, float]] | None:
    """Parses a 3D coordinate sequence (whitespace-separated x y z string or list of 3-tuples/lists)."""
    if isinstance(val, str):
        text = val.strip()
        if len(text) < 5 or len(text) > 500000:
            return None
        tokens = text.split()
        if len(tokens) < 9 or len(tokens) % 3 != 0:
            return None
        pts: list[tuple[float, float, float]] = []
        for idx in range(0, len(tokens), 3):
            x = safe_float(tokens[idx])
            y = safe_float(tokens[idx + 1])
            z = safe_float(tokens[idx + 2])
            if x is None or y is None or z is None:
                return None
            pts.append((x, y, z))
        return pts
    if isinstance(val, list) and len(val) >= 3:
        pts_list: list[tuple[float, float, float]] = []
        for item in val:
            if not isinstance(item, (list, tuple)) or len(item) < 3:
                return None
            x, y, z = safe_float(item[0]), safe_float(item[1]), safe_float(item[2])
            if x is None or y is None or z is None:
                return None
            pts_list.append((x, y, z))
        return pts_list
    return None


def _read_docs(question: Question, sources: Mapping[str, Source], data_dir: Path,
               max_doc_bytes: int) -> tuple[Source, list[DocInfo]]:
    db_sources: list[Source] = []
    doc_infos: list[DocInfo] = []
    for sid in dict.fromkeys(question.source_ids):
        src = sources.get(sid)
        if src is None:
            raise StoreError("missing_source")
        path = data_dir / src.file
        suffix = path.suffix.lower()
        if suffix in (".sqlite", ".sqlite3", ".db"):
            db_sources.append(src)
        elif suffix == ".gpkg":
            raise StoreError("geopackage")
        elif suffix in _DOC_EXTS:
            if not path.is_file():
                raise StoreError("missing_doc")
            if path.stat().st_size > max_doc_bytes:
                raise StoreError("doc_too_large")
            raw_text = path.read_text(encoding="utf-8")
            jdata: object | None = None
            if suffix == ".json":
                jdata = json.loads(raw_text)
                if not isinstance(jdata, (dict, list)):
                    raise StoreError("bad_json_doc")
            doc_infos.append(DocInfo(src, raw_text, jdata))
        else:
            raise StoreError("unsupported_source_format")
    if len(db_sources) != 1:
        raise StoreError("no_sqlite_source" if not db_sources else "multiple_sqlite_sources")
    return db_sources[0], doc_infos


def _collect_epsg_strings(obj: object, depth: int = 0) -> list[str]:
    """Collects short strings containing EPSG codes from nested JSON structures without hardcoding key names."""
    if depth > 4:
        return []
    out: list[str] = []
    if isinstance(obj, str):
        if len(obj) <= 500 and extract_epsg_codes(obj):
            out.append(obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(_collect_epsg_strings(v, depth + 1))
    elif isinstance(obj, list):
        for item in obj[:200]:
            out.extend(_collect_epsg_strings(item, depth + 1))
    return out


class LoadedStore:
    """Read-only handle to a discovered relational/graph SQLite DB plus its cached catalog and lookup index."""

    def __init__(
        self,
        db_source: Source,
        db_path: Path,
        docs: Sequence[DocInfo],
        catalog: StoreCatalog,
        verified_crs: VerifiedMetricCrs | None,
        lookup_db: Path | None,
        mem_lookup: tuple[dict[str, list[str]], dict[tuple[str, str], list[str]], dict[str, list[str]]] | None,
        max_db_bytes: int,
        timeout_ms: int,
    ) -> None:
        self.db_source = db_source
        self.db_path = db_path
        self.docs = tuple(docs)
        self.catalog = catalog
        self.verified_crs = verified_crs
        self.lookup_db = lookup_db
        self.mem_lookup = mem_lookup
        self.max_db_bytes = max_db_bytes
        self.timeout_ms = timeout_ms
        self.schema = catalog.schema

    def connect(self) -> sqlite3.Connection:
        return open_readonly(self.db_path, self.max_db_bytes)

    def fetch_entity(self, pk: str) -> EntityRecord | None:
        ent = self.schema.entity
        cols = [ent.pk_col, ent.labels_col, ent.props_col]
        if ent.ext_id_col:
            cols.insert(1, ent.ext_id_col)
        sql = (
            f"SELECT {', '.join(quote_ident(c) for c in cols)} FROM {quote_ident(ent.table)} "
            f"WHERE {quote_ident(ent.pk_col)} = ? LIMIT 1"
        )
        with closing(self.connect()) as conn, query_timeout(conn, self.timeout_ms):
            row = conn.execute(sql, (pk,)).fetchone()
        if row is None:
            return None
        if ent.ext_id_col:
            rpk, rext, rlbl, rprop = row
        else:
            rpk, rlbl, rprop = row
            rext = None
        labels = json.loads(rlbl) if isinstance(rlbl, str) else []
        props = json.loads(rprop) if isinstance(rprop, str) else {}
        if not isinstance(labels, list) or not isinstance(props, dict):
            return None
        return EntityRecord(str(rpk), str(rext) if rext is not None else None, tuple(str(x) for x in labels), props)

    def lookup_by_ext_id(self, value: str) -> list[str]:
        folded = value.strip().casefold()
        if not folded:
            return []
        if self.mem_lookup is not None:
            return list(self.mem_lookup[0].get(folded, ()))
        if self.lookup_db is not None and self.lookup_db.is_file():
            with closing(sqlite3.connect(f"{self.lookup_db.resolve().as_uri()}?mode=ro", uri=True)) as conn:
                rows = conn.execute("SELECT pk FROM ext_idx WHERE ext_folded = ? LIMIT 20", (folded,)).fetchall()
                return [str(r[0]) for r in rows]
        return []

    def lookup_by_type_num(self, type_word: str, num: str) -> list[str]:
        tw, nm = type_word.strip().casefold(), num.strip()
        if not tw or not nm:
            return []
        if self.mem_lookup is not None:
            return list(self.mem_lookup[1].get((tw, nm), ()))
        if self.lookup_db is not None and self.lookup_db.is_file():
            with closing(sqlite3.connect(f"{self.lookup_db.resolve().as_uri()}?mode=ro", uri=True)) as conn:
                rows = conn.execute(
                    "SELECT pk FROM typenum_idx WHERE kind = ? AND num = ? LIMIT 20", (tw, nm)
                ).fetchall()
                return [str(r[0]) for r in rows]
        return []

    def lookup_by_text(self, text: str) -> list[str]:
        folded = text.strip().casefold()
        if not folded:
            return []
        if self.mem_lookup is not None:
            return list(self.mem_lookup[2].get(folded, ()))
        if self.lookup_db is not None and self.lookup_db.is_file():
            with closing(sqlite3.connect(f"{self.lookup_db.resolve().as_uri()}?mode=ro", uri=True)) as conn:
                rows = conn.execute("SELECT pk FROM text_idx WHERE val_folded = ? LIMIT 20", (folded,)).fetchall()
                return [str(r[0]) for r in rows]
        return []

    def outgoing_links(self, pk: str, rel_type: str | None = None) -> list[tuple[str, str, str, dict[str, object]]]:
        """Returns [(link_pk, rel_type, end_pk, link_props)] for outgoing links from `pk`."""
        link = self.schema.link
        if link is None:
            return []
        cols = [link.pk_col, link.rel_type_col, link.end_col]
        if link.props_col:
            cols.append(link.props_col)
        where = f"{quote_ident(link.start_col)} = ?"
        params: list[object] = [pk]
        if rel_type is not None:
            where += f" AND {quote_ident(link.rel_type_col)} = ?"
            params.append(rel_type)
        sql = f"SELECT {', '.join(quote_ident(c) for c in cols)} FROM {quote_ident(link.table)} WHERE {where}"
        out: list[tuple[str, str, str, dict[str, object]]] = []
        with closing(self.connect()) as conn, query_timeout(conn, self.timeout_ms):
            for row in conn.execute(sql, params):
                epk, rt, end_pk = str(row[0]), str(row[1]), str(row[2])
                eprops: dict[str, object] = {}
                if link.props_col and isinstance(row[3], str):
                    parsed = json.loads(row[3])
                    if isinstance(parsed, dict):
                        eprops = parsed
                out.append((epk, rt, end_pk, eprops))
        return out

    def incoming_links(self, pk: str, rel_type: str | None = None) -> list[tuple[str, str, str]]:
        """Returns [(link_pk, rel_type, start_pk)] for incoming links to `pk`."""
        link = self.schema.link
        if link is None:
            return []
        where = f"{quote_ident(link.end_col)} = ?"
        params: list[object] = [pk]
        if rel_type is not None:
            where += f" AND {quote_ident(link.rel_type_col)} = ?"
            params.append(rel_type)
        sql = (
            f"SELECT {quote_ident(link.pk_col)}, {quote_ident(link.rel_type_col)}, {quote_ident(link.start_col)} "
            f"FROM {quote_ident(link.table)} WHERE {where}"
        )
        with closing(self.connect()) as conn, query_timeout(conn, self.timeout_ms):
            return [(str(r[0]), str(r[1]), str(r[2])) for r in conn.execute(sql, params)]


def _serialize_catalog(cat: StoreCatalog) -> dict[str, object]:
    ent = cat.schema.entity
    lnk = cat.schema.link
    met = cat.schema.meta
    return {
        "version": _CATALOG_VERSION,
        "schema": {
            "entity": {
                "table": ent.table, "pk_col": ent.pk_col, "ext_id_col": ent.ext_id_col,
                "labels_col": ent.labels_col, "props_col": ent.props_col, "all_cols": list(ent.all_cols),
            },
            "link": None if lnk is None else {
                "table": lnk.table, "pk_col": lnk.pk_col, "start_col": lnk.start_col,
                "end_col": lnk.end_col, "rel_type_col": lnk.rel_type_col, "props_col": lnk.props_col,
                "all_cols": list(lnk.all_cols),
            },
            "meta": None if met is None else {"table": met.table, "key_col": met.key_col, "val_col": met.val_col},
            "user_tables": list(cat.schema.user_tables),
        },
        "total_entities": cat.total_entities,
        "total_links": cat.total_links,
        "labels": {
            lb: {
                "count": lc.count,
                "prop_counts": dict(lc.prop_counts),
                "numeric": {
                    k: [ns.count, ns.missing, ns.total, ns.minimum, ns.maximum] for k, ns in lc.numeric.items()
                },
                "categorical": {k: dict(v) for k, v in lc.categorical.items()},
                "date_keys": list(lc.date_keys),
            }
            for lb, lc in cat.labels.items()
        },
        "rels": {
            rt: {
                "edge_count": rc.edge_count,
                "distinct_starts": rc.distinct_starts,
                "distinct_ends": rc.distinct_ends,
                "start_labels": dict(rc.start_labels),
                "end_labels": dict(rc.end_labels),
            }
            for rt, rc in cat.rels.items()
        },
        "metadata": dict(cat.metadata),
        "crs_texts": list(cat.crs_texts),
    }


def _deserialize_catalog(raw: dict[str, object]) -> StoreCatalog | None:
    if raw.get("version") != _CATALOG_VERSION:
        return None
    sc = raw.get("schema")
    if not isinstance(sc, dict):
        return None
    es = sc["entity"]
    entity = EntityTableSchema(
        es["table"], es["pk_col"], es["ext_id_col"], es["labels_col"], es["props_col"], tuple(es["all_cols"])
    )
    ls = sc.get("link")
    link = None if ls is None else LinkTableSchema(
        ls["table"], ls["pk_col"], ls["start_col"], ls["end_col"], ls["rel_type_col"], ls["props_col"],
        tuple(ls["all_cols"]),
    )
    ms = sc.get("meta")
    meta = None if ms is None else MetaTableSchema(ms["table"], ms["key_col"], ms["val_col"])
    schema = DbSchema(entity, link, meta, tuple(sc["user_tables"]))
    labels: dict[str, LabelCatalog] = {}
    for lb, ld in raw["labels"].items():  # type: ignore[union-attr]
        num = {
            k: NumericStats(int(v[0]), int(v[1]), float(v[2]), float(v[3]), float(v[4]))
            for k, v in ld["numeric"].items()
        }
        cat_map = {k: {str(vk): int(vv) for vk, vv in vm.items()} for k, vm in ld["categorical"].items()}
        labels[lb] = LabelCatalog(
            lb, int(ld["count"]), {str(k): int(v) for k, v in ld["prop_counts"].items()}, num, cat_map,
            tuple(ld["date_keys"]),
        )
    rels: dict[str, RelCatalog] = {}
    for rt, rd in raw["rels"].items():  # type: ignore[union-attr]
        rels[rt] = RelCatalog(
            rt, int(rd["edge_count"]), int(rd["distinct_starts"]), int(rd["distinct_ends"]),
            {str(k): int(v) for k, v in rd["start_labels"].items()},
            {str(k): int(v) for k, v in rd["end_labels"].items()},
        )
    return StoreCatalog(
        schema=schema,
        total_entities=int(raw["total_entities"]),  # type: ignore[arg-type]
        total_links=int(raw["total_links"]),  # type: ignore[arg-type]
        labels=labels,
        rels=rels,
        metadata=dict(raw["metadata"]),  # type: ignore[arg-type]
        crs_texts=tuple(str(x) for x in raw["crs_texts"]),  # type: ignore[union-attr]
    )


def _atomic_publish(tmp_path: Path, target_path: Path) -> bool:
    """Atomically moves `tmp_path` into `target_path`, tolerating concurrent publication by another process."""
    if target_path.is_file() and target_path.stat().st_size > 0:
        tmp_path.unlink(missing_ok=True)
        return True
    try:
        tmp_path.replace(target_path)
        return True
    except OSError:
        tmp_path.unlink(missing_ok=True)
        return target_path.is_file() and target_path.stat().st_size > 0


def _scan_store(
    conn: sqlite3.Connection,
    schema: DbSchema,
    max_rows: int,
    catalog_timeout_ms: int,
    lookup_db_path: Path | None,
) -> tuple[StoreCatalog, tuple[dict[str, list[str]], dict[tuple[str, str], list[str]], dict[str, list[str]]] | None]:
    ent = schema.entity
    label_counts: Counter[str] = Counter()
    prop_counts: dict[str, Counter[str]] = defaultdict(Counter)
    num_stats: dict[str, dict[str, list[float]]] = defaultdict(dict)  # [count, total, min, max]
    cat_vals: dict[str, dict[str, Counter[str] | None]] = defaultdict(dict)
    date_keys: dict[str, set[str]] = defaultdict(set)
    pk_to_labels: dict[str, tuple[str, ...]] = {}
    crs_texts: list[str] = []

    ext_idx: dict[str, list[str]] = defaultdict(list)
    typenum_idx: dict[tuple[str, str], list[str]] = defaultdict(list)
    text_idx: dict[str, list[str]] = defaultdict(list)

    cols = [ent.pk_col, ent.labels_col, ent.props_col]
    if ent.ext_id_col:
        cols.insert(1, ent.ext_id_col)
    sql = f"SELECT {', '.join(quote_ident(c) for c in cols)} FROM {quote_ident(ent.table)}"

    total_entities = 0
    with query_timeout(conn, catalog_timeout_ms):
        for row in conn.execute(sql):
            total_entities += 1
            if total_entities > max_rows:
                raise StoreError("too_many_rows")
            if ent.ext_id_col:
                rpk, rext, rlbl, rprop = row
            else:
                rpk, rlbl, rprop = row
                rext = None
            pk_str = str(rpk)
            lbl_obj = json.loads(rlbl) if isinstance(rlbl, str) else None
            prop_obj = json.loads(rprop) if isinstance(rprop, str) else None
            if not isinstance(lbl_obj, list) or not isinstance(prop_obj, dict):
                raise StoreError("malformed_entity_json")
            lbls = tuple(str(x) for x in lbl_obj if isinstance(x, str) and x)
            pk_to_labels[pk_str] = lbls

            pk_fold = pk_str.strip().casefold()
            if pk_fold:
                ext_idx[pk_fold].append(pk_str)
            if rext is not None:
                ext_s = str(rext).strip()
                if ext_s:
                    ext_f = ext_s.casefold()
                    if pk_str not in ext_idx.get(ext_f, ()):
                        ext_idx[ext_f].append(pk_str)
                    m_tn = _EXT_TYPE_NUM_RE.search(ext_s)
                    if m_tn is not None:
                        typenum_idx[(m_tn.group(1).casefold(), m_tn.group(2))].append(pk_str)

            for lb in lbls:
                label_counts[lb] += 1

            for k, v in prop_obj.items():
                if v is None:
                    continue
                if isinstance(v, str):
                    vlen = len(v)
                    if vlen == 0:
                        continue
                    if vlen > 200:
                        for lb in lbls:
                            prop_counts[lb][k] += 1
                        continue
                    sv = v.strip()
                    if not sv:
                        continue
                    if ("epsg" in sv.lower()) and extract_epsg_codes(sv) and sv not in crs_texts:
                        crs_texts.append(sv)
                    sv0 = sv[0]
                    is_date = len(sv) == 10 and sv[4] == "-" and sv[7] == "-" and sv[:4].isdecimal()
                    fval = safe_float(sv) if (not is_date and sv0 in "0123456789-+.") else None
                    is_short_str = (
                        fval is None and not is_date and len(sv) <= _MAX_INDEXED_TEXT_LEN
                        and sv0 not in ("{", "[", "<")
                    )
                    if is_short_str and " " in sv and "://" not in sv and "\n" not in sv and any(ch.isalpha() for ch in sv):
                        tf = sv.casefold()
                        bucket = text_idx[tf]
                        if len(bucket) <= 6 and pk_str not in bucket:
                            bucket.append(pk_str)
                    for lb in lbls:
                        prop_counts[lb][k] += 1
                        if is_date:
                            date_keys[lb].add(k)
                        elif fval is not None:
                            acc = num_stats[lb].get(k)
                            if acc is None:
                                num_stats[lb][k] = [1.0, fval, fval, fval]
                            else:
                                acc[0] += 1.0
                                acc[1] += fval
                                if fval < acc[2]:
                                    acc[2] = fval
                                if fval > acc[3]:
                                    acc[3] = fval
                        elif is_short_str:
                            cdict = cat_vals[lb].get(k, ...)
                            if cdict is ...:
                                cdict = Counter()
                                cat_vals[lb][k] = cdict
                            if cdict is not None:
                                cdict[sv] += 1
                                if len(cdict) > _HIGH_CARD_MARKER:
                                    cat_vals[lb][k] = None
                elif isinstance(v, (int, float)) and not isinstance(v, bool):
                    fval = float(v)
                    if math.isfinite(fval):
                        for lb in lbls:
                            prop_counts[lb][k] += 1
                            acc = num_stats[lb].get(k)
                            if acc is None:
                                num_stats[lb][k] = [1.0, fval, fval, fval]
                            else:
                                acc[0] += 1.0
                                acc[1] += fval
                                if fval < acc[2]:
                                    acc[2] = fval
                                if fval > acc[3]:
                                    acc[3] = fval
                else:
                    for lb in lbls:
                        prop_counts[lb][k] += 1

    filtered_text_idx = {k: v for k, v in text_idx.items() if len(v) <= 5}

    # Scan links table if present
    rel_edge_cnt: Counter[str] = Counter()
    rel_starts: dict[str, set[str]] = defaultdict(set)
    rel_ends: dict[str, set[str]] = defaultdict(set)
    rel_start_lbls: dict[str, Counter[str]] = defaultdict(Counter)
    rel_end_lbls: dict[str, Counter[str]] = defaultdict(Counter)
    total_links = 0
    if schema.link is not None:
        lnk = schema.link
        lsql = (
            f"SELECT {quote_ident(lnk.start_col)}, {quote_ident(lnk.end_col)}, {quote_ident(lnk.rel_type_col)} "
            f"FROM {quote_ident(lnk.table)}"
        )
        with query_timeout(conn, catalog_timeout_ms):
            for s_id, e_id, rtype in conn.execute(lsql):
                total_links += 1
                if total_links > max_rows * 4:
                    raise StoreError("too_many_links")
                rt = str(rtype)
                s_s, e_s = str(s_id), str(e_id)
                rel_edge_cnt[rt] += 1
                rel_starts[rt].add(s_s)
                rel_ends[rt].add(e_s)
                for lb in pk_to_labels.get(s_s, ()):
                    rel_start_lbls[rt][lb] += 1
                for lb in pk_to_labels.get(e_s, ()):
                    rel_end_lbls[rt][lb] += 1

    # Read metadata table if present
    metadata: dict[str, object] = {}
    if schema.meta is not None:
        met = schema.meta
        msql = f"SELECT {quote_ident(met.key_col)}, {quote_ident(met.val_col)} FROM {quote_ident(met.table)}"
        with query_timeout(conn, catalog_timeout_ms):
            for mk, mv in conn.execute(msql):
                if not isinstance(mk, str):
                    continue
                val: object = mv
                if isinstance(mv, str):
                    try:
                        val = json.loads(mv)
                    except (ValueError, RecursionError):
                        val = mv
                metadata[mk] = val
                if isinstance(val, str) and extract_epsg_codes(val) and val not in crs_texts:
                    crs_texts.append(val)

    labels_out: dict[str, LabelCatalog] = {}
    for lb, cnt in label_counts.items():
        num_out: dict[str, NumericStats] = {}
        for k, acc in num_stats[lb].items():
            nc = int(acc[0])
            num_out[k] = NumericStats(nc, cnt - nc, acc[1], acc[2], acc[3])
        cat_out: dict[str, dict[str, int]] = {}
        for k, ctr in cat_vals[lb].items():
            if ctr is not None and 0 < len(ctr) <= _TOP_VALUES_CAP:
                cat_out[k] = dict(ctr.most_common(_TOP_VALUES_CAP))
        labels_out[lb] = LabelCatalog(
            label=lb,
            count=cnt,
            prop_counts=dict(prop_counts[lb]),
            numeric=num_out,
            categorical=cat_out,
            date_keys=tuple(sorted(date_keys[lb])),
        )

    rels_out: dict[str, RelCatalog] = {}
    for rt, ecnt in rel_edge_cnt.items():
        rels_out[rt] = RelCatalog(
            rel_type=rt,
            edge_count=ecnt,
            distinct_starts=len(rel_starts[rt]),
            distinct_ends=len(rel_ends[rt]),
            start_labels=dict(rel_start_lbls[rt]),
            end_labels=dict(rel_end_lbls[rt]),
        )

    catalog = StoreCatalog(
        schema=schema,
        total_entities=total_entities,
        total_links=total_links,
        labels=labels_out,
        rels=rels_out,
        metadata=metadata,
        crs_texts=tuple(crs_texts),
    )

    if lookup_db_path is not None:
        tmp_path = lookup_db_path.parent / f".{lookup_db_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            lookup_db_path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(tmp_path)) as lconn:
                lconn.execute("PRAGMA journal_mode = OFF")
                lconn.execute("PRAGMA synchronous = OFF")
                lconn.execute("CREATE TABLE ext_idx (ext_folded TEXT, pk TEXT)")
                lconn.execute("CREATE TABLE typenum_idx (kind TEXT, num TEXT, pk TEXT)")
                lconn.execute("CREATE TABLE text_idx (val_folded TEXT, pk TEXT)")
                lconn.executemany(
                    "INSERT INTO ext_idx VALUES (?, ?)",
                    ((k, pk) for k, pks in ext_idx.items() for pk in pks),
                )
                lconn.executemany(
                    "INSERT INTO typenum_idx VALUES (?, ?, ?)",
                    ((k[0], k[1], pk) for k, pks in typenum_idx.items() for pk in pks),
                )
                lconn.executemany(
                    "INSERT INTO text_idx VALUES (?, ?)",
                    ((k, pk) for k, pks in filtered_text_idx.items() for pk in pks),
                )
                lconn.execute("CREATE INDEX idx_ext ON ext_idx(ext_folded)")
                lconn.execute("CREATE INDEX idx_tn ON typenum_idx(kind, num)")
                lconn.execute("CREATE INDEX idx_txt ON text_idx(val_folded)")
                lconn.commit()
            if _atomic_publish(tmp_path, lookup_db_path):
                return catalog, None
        except (OSError, sqlite3.Error):
            tmp_path.unlink(missing_ok=True)
            if lookup_db_path.is_file() and lookup_db_path.stat().st_size > 0:
                return catalog, None
    return catalog, (dict(ext_idx), dict(typenum_idx), filtered_text_idx)


def load_store(
    question: Question,
    sources: Mapping[str, Source],
    data_dir: Path,
    cache_dir: Path | None,
    *,
    max_db_bytes: int,
    max_rows: int,
    max_doc_bytes: int,
    timeout_ms: int,
    catalog_timeout_ms: int = 120000,
    max_tables: int = 32,
) -> LoadedStore:
    """Loads (or retrieves from cache) the relational store for `question.source_ids`."""
    db_src, docs = _read_docs(question, sources, data_dir, max_doc_bytes)
    db_path = data_dir / db_src.file
    if not is_candidate_sqlite_file(db_path, max_db_bytes):
        if db_path.is_file() and db_path.stat().st_size > max_db_bytes:
            raise StoreError("db_too_large")
        raise StoreError("not_relational_sqlite")

    own_key = (
        str(data_dir.resolve()),
        db_src.source_id,
        db_src.sha256,
        tuple((d.source.source_id, d.source.sha256) for d in docs),
    )
    cached = _MEM_CACHE.get(own_key)
    if cached is not None:
        if cached.verified_crs is None and question.context:
            ctx_crs = resolve_verified_crs([question.context])
            if ctx_crs is not None:
                return LoadedStore(
                    cached.db_source, cached.db_path, cached.docs, cached.catalog, ctx_crs,
                    cached.lookup_db, cached.mem_lookup, max_db_bytes, timeout_ms,
                )
        return cached

    cat_json_path: Path | None = None
    lookup_db_path: Path | None = None
    catalog: StoreCatalog | None = None
    mem_lookup: tuple[dict[str, list[str]], dict[tuple[str, str], list[str]], dict[str, list[str]]] | None = None

    if cache_dir is not None:
        sub = cache_dir / "relstore"
        tag = f"v{_CATALOG_VERSION}_{db_src.sha256[:16]}"
        cat_json_path = sub / f"catalog_{tag}.json"
        lookup_db_path = sub / f"lookup_{tag}.sqlite"
        if cat_json_path.is_file() and lookup_db_path.is_file():
            try:
                loaded_raw = json.loads(cat_json_path.read_text(encoding="utf-8"))
                if isinstance(loaded_raw, dict):
                    catalog = _deserialize_catalog(loaded_raw)
            except (OSError, ValueError, KeyError, TypeError):
                catalog = None

    if catalog is None:
        eff_cat_ms = max(timeout_ms, catalog_timeout_ms)
        with closing(open_readonly(db_path, max_db_bytes)) as conn:
            schema = discover_schema(conn, max_tables=max_tables, timeout_ms=eff_cat_ms)
            catalog, mem_lookup = _scan_store(conn, schema, max_rows, eff_cat_ms, lookup_db_path)
        if cat_json_path is not None and mem_lookup is None:
            tmp_json = cat_json_path.parent / f".{cat_json_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
            try:
                cat_json_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_json.write_text(json.dumps(_serialize_catalog(catalog), ensure_ascii=False), encoding="utf-8")
                _atomic_publish(tmp_json, cat_json_path)
            except OSError:
                tmp_json.unlink(missing_ok=True)

    # Resolve verified projected CRS: source DB metadata and companion docs take precedence over Context.
    doc_crs_cands: list[str] = list(catalog.crs_texts)
    for d in docs:
        if d.json_data is not None:
            doc_crs_cands.extend(_collect_epsg_strings(d.json_data))
        doc_crs_cands.append(d.text)
    verified_crs = resolve_verified_crs(doc_crs_cands)
    if verified_crs is None and question.context:
        verified_crs = resolve_verified_crs([question.context])

    store = LoadedStore(
        db_source=db_src,
        db_path=db_path,
        docs=docs,
        catalog=catalog,
        verified_crs=verified_crs,
        lookup_db=lookup_db_path if mem_lookup is None else None,
        mem_lookup=mem_lookup,
        max_db_bytes=max_db_bytes,
        timeout_ms=timeout_ms,
    )
    if len(_MEM_CACHE) >= _CACHE_SIZE:
        _MEM_CACHE.pop(next(iter(_MEM_CACHE)))
    _MEM_CACHE[own_key] = store
    return store
