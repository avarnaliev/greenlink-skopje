"""Package E1 on the SQL session (29.11.2026): the conditions that empty a SELECT, the one stored value a condition
means, and the closest stored values. Invented sources; an experiment for measuring (decision of 29.11.2026)."""
import hashlib
from pathlib import Path

from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Source
from genai_skopje.sql.engine import SqlSession
from genai_skopje.sql.emptywhere import split_where
from genai_skopje.sql.store import SqlStore
from genai_skopje.tools.config import load_tool_settings

RAW = ("permit,district,area\nP1,Centar,120\nP2,Aerodrom,80\nP3,Centar,40\nP4,Karpoš,10\n"
       "P5,Gazi Baba,5\nP6,gazi  baba ,6\n").encode()


def _session(tmp_path: Path, raw: bytes = RAW, **kw):
    data_dir = tmp_path / "data"
    full = data_dir / "sources" / "permits.csv"
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(raw)
    src = Source("S1", "sources/permits.csv", "t", "permits.csv", "pub", "CC0", len(raw),
                 hashlib.sha256(raw).hexdigest())
    with SqlStore(data_dir, load_reader_settings(None), load_tool_settings(None), tmp_path / "cache") as store:
        mat = store.materialize(src)
    return SqlSession([("S1", mat)], **kw)


def test_split():
    assert split_where("SELECT a FROM t WHERE x = 1 OR y = 2") is None
    assert split_where("SELECT a FROM t WHERE x IN (SELECT 1)") is None
    assert split_where("SELECT a FROM t") is None
    s = split_where("SELECT a FROM t p JOIN u ON p.k=u.k WHERE x BETWEEN 1 AND 2 AND (y = 'a or b' OR z=1) "
                    "AND CASE WHEN a AND b THEN 1 END GROUP BY a")
    assert s is not None and s.from_clause == "t p JOIN u ON p.k=u.k"
    assert [s.statement[a:b] for a, b in s.conditions] == [
        "x BETWEEN 1 AND 2", "(y = 'a or b' OR z=1)", "CASE WHEN a AND b THEN 1 END"]


def test_fix_one(tmp_path):
    with _session(tmp_path) as s:
        q = "SELECT permit FROM permits WHERE area > 1 AND district = 'centar '"
        assert not s.execute(q).rows
        d = s.diagnose_empty(q, max_values=2, max_distinct=20000)
        assert d.conditions == ("district = 'centar '",)
        assert d.query == "SELECT permit FROM permits WHERE area > 1 AND district = 'Centar'"
        assert d.note == "replaced 'centar ' with 'Centar' in district"
        assert "closest stored values of permits.district: 'Centar'" in d.hint
        d = s.diagnose_empty("SELECT permit FROM permits p WHERE p.district IN ('KARPOS')", max_values=0, max_distinct=20000)
        assert "'Karpoš'" in d.query and d.hint == "p.district IN ('KARPOS') alone matches no row"


def test_two_and_numeric_and_none(tmp_path):
    with _session(tmp_path) as s:
        d = s.diagnose_empty("SELECT * FROM permits WHERE district = 'GAZI BABA'", max_values=3, max_distinct=20000)
        assert d.query == "" and "closest" in d.hint
        d = s.diagnose_empty("SELECT * FROM permits WHERE district = 'Centar' AND area = 999", max_values=3, max_distinct=20000)
        assert d.conditions == ("area = 999",) and d.query == "" and d.hint == "area = 999 alone matches no row"
        d = s.diagnose_empty("SELECT * FROM permits WHERE district = 'Centar' AND area = 80", max_values=3, max_distinct=20000)
        assert d is None
        d = s.diagnose_empty("SELECT * FROM permits WHERE district = 'Zzzz' AND area < 0", max_values=1, max_distinct=20000)
        assert d.conditions == ("district = 'Zzzz'", "area < 0") and d.query == ""


def test_budget(tmp_path):
    raw = ("permit,district\n" + "".join(f"P{i},D{i}\n" for i in range(3000))).encode()
    with _session(tmp_path, raw, execute_max_vm_steps=100, progress_steps=10) as s:
        assert s.diagnose_empty("SELECT * FROM permits WHERE district = 'x'", max_values=3, max_distinct=20000) is None


def test_aggregate_without_group():
    from genai_skopje.sql.emptywhere import aggregate_without_group
    assert aggregate_without_group("SELECT COUNT(*) AS n FROM t WHERE x = 'a'")
    assert aggregate_without_group("SELECT ROUND(SUM(a), 2) FROM t WHERE x = 'a'")
    assert not aggregate_without_group("SELECT a FROM t WHERE x = 'a'")
    assert not aggregate_without_group("SELECT x, COUNT(*) FROM t WHERE y = 1 GROUP BY x")
    assert not aggregate_without_group("SELECT 'count(' AS s, a FROM t WHERE x = 1")


def test_the_closest_values_come_from_a_limited_sample(tmp_path):
    # Review 1 (29.11.2026): the closest values are read from the first distinct_sample_rows rows only.
    raw = ("permit,district\n" + "".join(f"P{i},District {i}\n" for i in range(2000))).encode()
    with _session(tmp_path, raw, distinct_sample_rows=10) as s:
        d = s.diagnose_empty("SELECT * FROM permits WHERE district = 'District 1999x'", max_values=3, max_distinct=20000)
        assert d.query == "" and "'District 1999'" not in d.hint and "'District 1'" in d.hint
        fixed = s.diagnose_empty("SELECT * FROM permits WHERE district = 'district  1999'", max_values=0, max_distinct=20000)
        assert fixed.query == "SELECT * FROM permits WHERE district = 'District 1999'"


def test_a_column_over_the_distinct_limit_gets_only_the_hint(tmp_path):
    # Review 2 (29.11.2026): over max_distinct values no replacement, so that "exactly one" stays true; the hint stays.
    raw = ("permit,district\n" + "".join(f"P{i},District {i}\n" for i in range(12))).encode()
    with _session(tmp_path, raw) as s:
        q = "SELECT * FROM permits WHERE district = 'district  7'"
        over = s.diagnose_empty(q, max_values=2, max_distinct=11)
        assert over.query == "" and over.note == ""
        assert over.hint.startswith("district = 'district  7' alone matches no row; closest stored values")
        at = s.diagnose_empty(q, max_values=2, max_distinct=12)
        assert at.query == "SELECT * FROM permits WHERE district = 'District 7'"
