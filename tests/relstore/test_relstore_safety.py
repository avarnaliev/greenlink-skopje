"""Safety, boundary, corrupt-file, GeoPackage rejection, timeout, CRS gate, atomic cache, and off-hash tests."""

import hashlib
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest

from genai_skopje.answering.config import load_run_settings
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.dataset import Source
from genai_skopje.families.provider import NotRecognized
from genai_skopje.relstore.catalog import _MEM_CACHE, load_store
from genai_skopje.relstore.db import QueryTimeoutError, open_readonly, query_timeout, quote_ident
from genai_skopje.relstore.geometry import format_decimal, safe_int
from genai_skopje.relstore.provider import RelstoreProvider
from relstore.relstorefixtures import build_synthetic_yard, make_question, make_settings


class _NoAsk:
    prompts = None

    def __call__(self, *args, **kwargs):
        raise AssertionError("no model call")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_quote_ident_and_readonly_write_rejection(tmp_path: Path):
    assert quote_ident('weird"col; --') == '"weird""col; --"'
    data_dir, sources, _ = build_synthetic_yard(tmp_path)
    db_path = data_dir / sources["S_DB"].file
    with closing(open_readonly(db_path, 10_000_000)) as conn:
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("CREATE TABLE injected (x INT)")


def test_rejects_geopackage_by_extension_magic_and_table(tmp_path: Path):
    _MEM_CACHE.clear()
    settings = make_settings(tmp_path)
    provider = RelstoreProvider()
    src_dir = tmp_path / "sources"
    src_dir.mkdir()

    # 1. .gpkg extension rejected immediately
    gpkg = src_dir / "layer.gpkg"
    with closing(sqlite3.connect(gpkg)) as conn:
        conn.execute("CREATE TABLE gpkg_contents (table_name TEXT, data_type TEXT)")
    s1 = Source("S1", "sources/layer.gpkg", "S", "layer.gpkg", "T", "MIT", gpkg.stat().st_size, _sha(gpkg))
    q1 = make_question("Q1", "Total item count?", "", ("S1",))
    with pytest.raises(NotRecognized, match="geopackage"):
        provider.recognize(q1, {"S1": s1}, tmp_path, (), settings)

    # 2. .sqlite file containing gpkg_contents table rejected
    gpkg_sql = src_dir / "disguised.sqlite"
    with closing(sqlite3.connect(gpkg_sql)) as conn:
        conn.execute("CREATE TABLE gpkg_contents (table_name TEXT, data_type TEXT)")
        conn.execute("CREATE TABLE items (id TEXT PRIMARY KEY, labels TEXT, props TEXT)")
    s2 = Source("S2", "sources/disguised.sqlite", "S", "disguised.sqlite", "T", "MIT", gpkg_sql.stat().st_size, _sha(gpkg_sql))
    q2 = make_question("Q2", "Total item count?", "", ("S2",))
    with pytest.raises(NotRecognized, match="geopackage"):
        provider.recognize(q2, {"S2": s2}, tmp_path, (), settings)

    # 3. .sqlite file with GPKG header magic (application_id = 0x47504B47) rejected
    magic_sql = src_dir / "magic.sqlite"
    with closing(sqlite3.connect(magic_sql)) as conn:
        conn.execute("PRAGMA application_id = 1196444487")  # b'GPKG'
        conn.execute("CREATE TABLE t (id TEXT PRIMARY KEY)")
    s3 = Source("S3", "sources/magic.sqlite", "S", "magic.sqlite", "T", "MIT", magic_sql.stat().st_size, _sha(magic_sql))
    q3 = make_question("Q3", "Total item count?", "", ("S3",))
    with pytest.raises(NotRecognized):
        provider.recognize(q3, {"S3": s3}, tmp_path, (), settings)


def test_unverified_crs_suppresses_geometry_but_keeps_counts(tmp_path: Path):
    _MEM_CACHE.clear()
    data_dir, sources, sids = build_synthetic_yard(tmp_path, crs_code=None)
    settings = make_settings(tmp_path)
    provider = RelstoreProvider()

    # Counts still work without verified CRS
    q_cnt = make_question("Q_CNT", "Total Basin count?", "", sids)
    assert provider.recognize(q_cnt, sources, data_dir, (), settings) is not None

    # Spatial distance is suppressed when CRS is unverified -> NotRecognized
    q_dist = make_question("Q_DIST", "Straight distance between CRN-101 and dep:bay/8842?", "", sids)
    with pytest.raises(NotRecognized, match="no_facts_for_part"):
        provider.recognize(q_dist, sources, data_dir, (), settings)

    # 3D ring surface area is suppressed when CRS is unverified -> NotRecognized
    q_surf = make_question("Q_SURF", "Polygon surface area of CRN-102 CanopyPlate?", "", sids)
    with pytest.raises(NotRecognized, match="no_facts_for_part"):
        provider.recognize(q_surf, sources, data_dir, (), settings)


def test_size_and_row_limits_exact_boundary(tmp_path: Path):
    _MEM_CACHE.clear()
    data_dir, sources, sids = build_synthetic_yard(tmp_path)
    db_size = (data_dir / sources["S_DB"].file).stat().st_size
    q = make_question("Q_BND", "Total Basin count?", "", sids)
    provider = RelstoreProvider()

    (tmp_path / "ok").mkdir(exist_ok=True)
    st_ok = make_settings(tmp_path / "ok", relstore_max_db_bytes=db_size)
    assert provider.recognize(q, sources, data_dir, (), st_ok) is not None

    _MEM_CACHE.clear()
    (tmp_path / "fail").mkdir(exist_ok=True)
    st_fail = make_settings(tmp_path / "fail", relstore_max_db_bytes=db_size - 1)
    with pytest.raises(NotRecognized, match="db_too_large"):
        provider.recognize(q, sources, data_dir, (), st_fail)

    with closing(sqlite3.connect(data_dir / sources["S_DB"].file)) as conn:
        row_cnt = conn.execute("SELECT count(*) FROM assets").fetchone()[0]
    _MEM_CACHE.clear()
    (tmp_path / "rok").mkdir(exist_ok=True)
    st_rok = make_settings(tmp_path / "rok", relstore_max_rows=row_cnt)
    assert provider.recognize(q, sources, data_dir, (), st_rok) is not None

    _MEM_CACHE.clear()
    (tmp_path / "rfail").mkdir(exist_ok=True)
    st_rfail = make_settings(tmp_path / "rfail", relstore_max_rows=row_cnt - 1)
    with pytest.raises(NotRecognized, match="too_many_rows"):
        provider.recognize(q, sources, data_dir, (), st_rfail)


def test_corrupt_damaged_and_edge_inputs_return_not_recognized(tmp_path: Path):
    _MEM_CACHE.clear()
    settings = make_settings(tmp_path)
    provider = RelstoreProvider()
    src_dir = tmp_path / "sources"
    src_dir.mkdir()

    # 1. Garbage non-SQLite file
    bad_db = src_dir / "bad.sqlite"
    bad_db.write_bytes(b"not a database at all" * 10)
    s_bad = Source("S_BAD", "sources/bad.sqlite", "S", "bad.sqlite", "T", "MIT", bad_db.stat().st_size, _sha(bad_db))
    with pytest.raises(NotRecognized):
        provider.recognize(make_question("Q", "Total item count?", "", ("S_BAD",)), {"S_BAD": s_bad}, tmp_path, (), settings)

    # 2. Malformed JSON in properties column
    mal_db = src_dir / "mal.sqlite"
    with closing(sqlite3.connect(mal_db)) as conn:
        conn.execute("CREATE TABLE t (id TEXT PRIMARY KEY, lbl TEXT, prp TEXT)")
        conn.execute("INSERT INTO t VALUES ('1', '[\"Crate\"]', '{\"ok\": 1}')")
        conn.execute("INSERT INTO t VALUES ('2', '[\"Crate\"]', '{broken json')")
        conn.commit()
    s_mal = Source("S_MAL", "sources/mal.sqlite", "S", "mal.sqlite", "T", "MIT", mal_db.stat().st_size, _sha(mal_db))
    with pytest.raises(NotRecognized):
        provider.recognize(make_question("Q2", "Total Crate count?", "", ("S_MAL",)), {"S_MAL": s_mal}, tmp_path, (), settings)

    # 3. Ambiguous schema (two entity tables)
    amb_db = src_dir / "amb.sqlite"
    with closing(sqlite3.connect(amb_db)) as conn:
        for t in ("tbl_a", "tbl_b"):
            conn.execute(f"CREATE TABLE {t} (id TEXT PRIMARY KEY, lbl TEXT, prp TEXT)")
            conn.execute(f"INSERT INTO {t} VALUES ('1', '[\"A\"]', '{{\"x\": 1}}')")
        conn.commit()
    s_amb = Source("S_AMB", "sources/amb.sqlite", "S", "amb.sqlite", "T", "MIT", amb_db.stat().st_size, _sha(amb_db))
    with pytest.raises(NotRecognized, match="ambiguous_entity_table"):
        provider.recognize(make_question("Q3", "Total A count?", "", ("S_AMB",)), {"S_AMB": s_amb}, tmp_path, (), settings)

    # 4. Non-UTF8 companion guide document
    data_dir, sources, sids = build_synthetic_yard(tmp_path / "u")
    (data_dir / sources["S_GUIDE"].file).write_bytes(b"\xff\xfe\xfd\x00invalid utf8")
    _MEM_CACHE.clear()
    with pytest.raises(NotRecognized):
        provider.recognize(make_question("Q4", "Total Basin count?", "", sids), sources, data_dir, (), settings)

    # 5. Deeply nested JSON (RecursionError) & wrong JSON root type
    data_dir2, sources2, sids2 = build_synthetic_yard(tmp_path / "rec")
    (data_dir2 / sources2["S_META"].file).write_text("[" * 25000 + "]" * 25000, encoding="utf-8")
    _MEM_CACHE.clear()
    with pytest.raises(NotRecognized):
        provider.recognize(make_question("Q5", "Total Basin count?", "", sids2), sources2, data_dir2, (), settings)

    data_dir3, sources3, sids3 = build_synthetic_yard(tmp_path / "badtype")
    (data_dir3 / sources3["S_META"].file).write_text("12345", encoding="utf-8")
    _MEM_CACHE.clear()
    with pytest.raises(NotRecognized, match="bad_json_doc"):
        provider.recognize(make_question("Q6", "Total Basin count?", "", sids3), sources3, data_dir3, (), settings)


def test_safe_int_decimal_and_redos_resistance(tmp_path: Path):
    assert safe_int("²") is None
    assert safe_int("9" * 5000) is None
    assert safe_int("-42") == -42
    assert format_decimal(float("inf"), 2) is None
    assert format_decimal(float("nan"), 2) is None
    assert format_decimal(1e30, 2) is None
    assert format_decimal(2.345, 2) == "2.35"

    _MEM_CACHE.clear()
    data_dir, sources, sids = build_synthetic_yard(tmp_path)
    settings = make_settings(tmp_path)
    provider = RelstoreProvider()
    huge = "a" * 200_000
    q = make_question("Q_REDOS", f"Total Basin count {huge}?", huge, sids)
    t0 = time.perf_counter()
    rec = provider.recognize(q, sources, data_dir, (), settings)
    assert rec is not None
    assert time.perf_counter() - t0 < 0.5


def test_query_timeout_and_separate_catalog_timeout_setting(tmp_path: Path):
    db_path = tmp_path / "t.sqlite"
    with closing(sqlite3.connect(db_path)) as conn:
        conn.execute("CREATE TABLE nums (n INT PRIMARY KEY)")
        conn.executemany("INSERT INTO nums VALUES (?)", ((i,) for i in range(500)))
        conn.commit()
    with closing(open_readonly(db_path, 10_000_000)) as conn:
        with pytest.raises(QueryTimeoutError):
            with query_timeout(conn, timeout_ms=1):
                conn.execute(
                    "SELECT count(*) FROM nums a, nums b, nums c WHERE a.n + b.n + c.n > -1"
                ).fetchall()

    # Verify separate catalog timeout setting (larger than per-query timeout) is loaded & passed cleanly
    settings = make_settings(tmp_path, relstore_query_timeout_seconds=12.0, relstore_catalog_timeout_seconds=180.0)
    assert settings.answering.relstore_query_timeout_seconds == 12.0
    assert settings.answering.relstore_catalog_timeout_seconds == 180.0

    _MEM_CACHE.clear()
    data_dir, sources, sids = build_synthetic_yard(tmp_path / "cat")
    cache_dir = tmp_path / "cat_cache"
    q = make_question("Q_CAT", "Total Basin count?", "", sids)
    store = load_store(
        q, sources, data_dir, cache_dir,
        max_db_bytes=10_000_000, max_rows=10_000, max_doc_bytes=100_000,
        timeout_ms=1000, catalog_timeout_ms=90000,
    )
    assert store.timeout_ms == 1000
    assert store.lookup_db is not None and store.lookup_db.is_file()


def test_atomic_concurrent_cache_persistence_and_readonly_source(tmp_path: Path):
    _MEM_CACHE.clear()
    data_dir, sources, sids = build_synthetic_yard(tmp_path)
    cache_dir = tmp_path / "cache"
    db_path = data_dir / sources["S_DB"].file
    orig_sha = _sha(db_path)
    settings = make_settings(tmp_path)
    provider = RelstoreProvider()
    q = make_question("Q_C", "Total Basin count?", "", sids)

    # Concurrent cold builds against the same fresh cache_dir must all succeed without leftover .tmp files
    def _worker(_idx: int) -> str:
        _MEM_CACHE.clear()
        rec = provider.recognize(q, sources, data_dir, (), settings, cache_dir)
        assert rec is not None
        return rec.facts(_NoAsk())[0].sentence

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(_worker, range(4)))
    assert len(set(results)) == 1
    assert _sha(db_path) == orig_sha  # Source DB untouched
    rel_cache = cache_dir / "relstore"
    assert rel_cache.is_dir()
    assert not list(rel_cache.glob("*.tmp"))

    # Disk cache hit after clearing memory cache yields identical fact
    _MEM_CACHE.clear()
    rec2 = provider.recognize(q, sources, data_dir, (), settings, cache_dir)
    assert rec2 is not None
    assert rec2.facts(_NoAsk())[0].sentence == results[0]


def test_context_cannot_trigger_kind_without_question_cue(tmp_path: Path):
    _MEM_CACHE.clear()
    data_dir, sources, sids = build_synthetic_yard(tmp_path)
    settings = make_settings(tmp_path)
    provider = RelstoreProvider()
    q = make_question(
        "Q_NOCUE",
        "Describe the colour scheme of this dock.",
        "Crane mass_kg mean; EPSG:32633.",
        sids,
    )
    with pytest.raises(NotRecognized, match="unhandled_part"):
        provider.recognize(q, sources, data_dir, (), settings)


def test_off_equals_identical_run_hash(tmp_path: Path):
    prompts = load_prompts()
    base = load_run_settings()
    assert not base.answering.family_relstore
    assert not RelstoreProvider().enabled(base.answering)

    cfg = tmp_path / "off_override.toml"
    cfg.write_text(
        "[answering]\n"
        "family_relstore = false\n"
        "relstore_catalog_timeout_seconds = 300.0\n"
        "relstore_query_timeout_seconds = 25.0\n"
        "relstore_default_decimals = 4\n"
        'relstore_words = ["count:custom"]\n',
        encoding="utf-8",
    )
    over = load_run_settings(cfg)
    assert over.run_hash(prompts.hashes) == base.run_hash(prompts.hashes)
    assert over.prompt_hashes(prompts.hashes) == base.prompt_hashes(prompts.hashes)
