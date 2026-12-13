"""Tests for the safe read-only SQL executor and native SQLite Auto-Provenance (Round 001, CTDD).

Verifies:
- SELECT, CTE, JOIN, GROUP BY, window functions work accurately across multiple sources;
- Authorizer strictly denies INSERT, UPDATE, DELETE, CREATE, DROP, ALTER, ATTACH, DETACH, PRAGMA, VACUUM,
  REINDEX, transactions, load_extension, zeroblob/randomblob, and multi-statement queries;
- Timeout via progress handler aborts runaway queries cleanly;
- Result row limit truncates large results and reports `truncated=True`;
- > 10 tabular sources (exceeding SQLite's MAX_ATTACHED=10 limit) all query seamlessly in one session;
- Native SQLITE_READ authorizer provenance builds valid, resolvable evidence lines for every format!
"""

import io
import json
import sqlite3
import zipfile
from pathlib import Path

import pytest

from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Source
from genai_skopje.locators import evidence_problem
from genai_skopje.sql.engine import MAX_ATTACH_SOURCES, SqlSession
from genai_skopje.sql.store import SqlStore
from genai_skopje.tools.config import load_tool_settings


def _sha256(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _src(data_dir: Path, name: str, raw: bytes, sid: str) -> Source:
    rel_path = f"sources/{name.lstrip('/')}"
    full = data_dir / rel_path
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(raw)
    return Source(sid, rel_path, "test", Path(name).name, "pub", "CC0", len(raw), _sha256(full))


def test_select_join_group_by_and_collision_resolution(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    s1 = _src(data_dir, "data.csv", b"id,city,val\n1,North,10\n2,South,25\n", "SRC1")
    s2 = _src(data_dir, "data_b.csv", b"id,city,val\n1,North,30\n2,South,5\n", "SRC2")
    s3 = _src(data_dir, "same_name/data.csv", b"id,extra\n1,X\n2,Y\n", "SRC3")
    readers, tools = load_reader_settings(), load_tool_settings()

    with SqlStore(data_dir, readers, tools, tmp_path / "cache") as store:
        mat = [("S1", store.materialize(s1)), ("S2", store.materialize(s2)), ("S3", store.materialize(s3))]
        with SqlSession(mat, max_rows=50, timeout_ms=2000) as session:
            # S1 and S3 both have table stem 'data' -> disambiguated with alias prefix; S2 ('data_b') stays short.
            names = [t.sql_name for t in session.tables]
            assert "s1_data" in names and "s3_data" in names and "data_b" in names

            res = session.execute(
                "SELECT a.city, a.val + b.val AS total, c.extra "
                "FROM s1_data a JOIN data_b b ON a.id = b.id JOIN s3_data c ON a.id = c.id "
                "ORDER BY total DESC"
            )
            assert res.ok and not res.truncated
            assert res.columns == ("city", "total", "extra")
            assert res.rows == (("North", 40, "X"), ("South", 30, "Y"))
            # Provenance captured all 3 underlying sources automatically via SQLITE_READ!
            prov_sources = {item.source_id for item in session.provenance()}
            assert prov_sources == {"SRC1", "SRC2", "SRC3"}

            # _manifest table exposes every table cleanly.
            mf = session.execute("SELECT source_alias, table_name, row_count FROM _manifest ORDER BY table_name")
            assert mf.ok and len(mf.rows) == 3


@pytest.mark.parametrize("bad_sql", [
    "INSERT INTO items VALUES (9, 'x', 1)",
    "UPDATE items SET v = 99",
    "DELETE FROM items",
    "DROP TABLE items",
    "CREATE TABLE evil (a INT)",
    "CREATE TEMP TABLE evil (a INT)",
    "ALTER TABLE items ADD COLUMN z TEXT",
    "ATTACH DATABASE ':memory:' AS extra",
    "DETACH DATABASE db_0",
    "PRAGMA journal_mode = WAL",
    "PRAGMA user_version = 1",
    "VACUUM",
    "REINDEX",
    "BEGIN TRANSACTION",
    "SELECT load_extension('evil')",
    "SELECT zeroblob(1000000)",
    "SELECT randomblob(1000)",
    "SELECT * FROM items; DROP TABLE items",
    "   ",
])
def test_authorizer_strictly_denies_writes_pragmas_attach_and_unsafe_functions(tmp_path: Path, bad_sql: str) -> None:
    data_dir = tmp_path / "data"
    s1 = _src(data_dir, "items.csv", b"name,v\nA,1\nB,2\n", "SRC1")
    with SqlStore(data_dir, load_reader_settings(), load_tool_settings(), tmp_path / "cache") as store:
        mat = [("S1", store.materialize(s1))]
        with SqlSession(mat, max_rows=50, timeout_ms=2000) as session:
            res = session.execute(bad_sql)
            assert not res.ok
            assert res.error_code in ("denied", "syntax", "empty")
            # Table stays intact and readable afterwards.
            check = session.execute("SELECT COUNT(*) FROM items")
            assert check.ok and check.rows == ((2,),)


def test_timeout_aborts_runaway_query_and_recovers(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    s1 = _src(data_dir, "items.csv", b"name,v\nA,1\n", "SRC1")
    with SqlStore(data_dir, load_reader_settings(), load_tool_settings(), tmp_path / "cache") as store:
        mat = [("S1", store.materialize(s1))]
        with SqlSession(mat, max_rows=50, timeout_ms=40) as session:
            res = session.execute(
                "WITH RECURSIVE inf(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM inf) SELECT SUM(n) FROM inf"
            )
            assert not res.ok
            assert res.error_code == "timeout"
            # Subsequent normal query still works!
            ok = session.execute("SELECT name FROM items")
            assert ok.ok and ok.rows == (("A",),)


def test_row_limit_truncates_and_error_hints_help_model_repair(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    lines = ["id,amount", *(f"{i},{i * 10}" for i in range(1, 26))]
    s1 = _src(data_dir, "sales.csv", ("\n".join(lines) + "\n").encode("utf-8"), "SRC1")
    with SqlStore(data_dir, load_reader_settings(), load_tool_settings(), tmp_path / "cache") as store:
        mat = [("S1", store.materialize(s1))]
        with SqlSession(mat, max_rows=5, timeout_ms=2000) as session:
            res = session.execute("SELECT _row, id, amount FROM sales ORDER BY id")
            assert res.ok and res.truncated and len(res.rows) == 5

            miss_tbl = session.execute("SELECT * FROM nonexistent")
            assert not miss_tbl.ok and miss_tbl.error_code == "no_such_table"
            assert "sales" in miss_tbl.error_message

            miss_col = session.execute("SELECT wrong_col FROM sales")
            assert not miss_col.ok and miss_col.error_code == "no_such_column"
            assert "amount" in miss_col.error_message


def test_more_than_ten_sources_exceeding_max_attached_all_query_in_one_session(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    sources = [
        _src(data_dir, f"part_{i:02d}.csv", f"k,v\n{i},{i * 10}\n".encode("utf-8"), f"SRC{i:02d}")
        for i in range(1, MAX_ATTACH_SOURCES + 4)  # 12 sources > MAX_ATTACHED (10)!
    ]
    with SqlStore(data_dir, readers, tools, tmp_path / "cache") as store:
        mat = [(f"S{i}", store.materialize(s)) for i, s in enumerate(sources, start=1)]
        with SqlSession(mat, max_rows=50, timeout_ms=3000) as session:
            assert len(session.tables) == len(sources)
            union_sql = " UNION ALL ".join(f"SELECT k, v FROM {t.sql_name}" for t in session.tables)
            res = session.execute(f"SELECT COUNT(*), SUM(v) FROM ({union_sql})")
            assert res.ok
            expected_count = len(sources)
            expected_sum = sum(i * 10 for i in range(1, expected_count + 1))
            assert res.rows == ((expected_count, expected_sum),)
            assert len({p.source_id for p in session.provenance()}) == expected_count


def test_provenance_evidence_lines_resolve_across_all_formats(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    s_csv = _src(data_dir, "a.csv", b"k,v\nx,10\ny,20\n", "S_CSV")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("stops.txt", "stop_id,name\n1,Main\n")
    s_zip = _src(data_dir, "feed.zip", buf.getvalue(), "S_ZIP")
    s_geo = _src(data_dir, "pts.geojson", json.dumps({
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "properties": {"n": "P1"}, "geometry": {"type": "Point", "coordinates": [1, 2]}}],
    }).encode("utf-8"), "S_GEO")
    s_json = _src(data_dir, "arr.json", json.dumps({"items": [{"code": "C1", "v": 7}]}).encode("utf-8"), "S_JSON")
    sources_map = {s.source_id: s for s in (s_csv, s_zip, s_geo, s_json)}

    with SqlStore(data_dir, readers, tools, tmp_path / "cache") as store:
        mat = [(f"S{i}", store.materialize(s)) for i, s in enumerate((s_csv, s_zip, s_geo, s_json), start=1)]
        with SqlSession(mat, max_rows=50, timeout_ms=2000) as session:
            assert session.execute("SELECT _row, k, v FROM a WHERE k = 'y'").ok
            assert session.execute("SELECT COUNT(*) FROM stops").ok
            assert session.execute("SELECT _row, n FROM pts").ok
            assert session.execute("SELECT _row, code FROM items").ok
            lines = session.evidence_lines(sources_map, max_citations=6, max_claim_chars=200)
            assert len(lines) == 4
            for line in lines:
                assert evidence_problem(line, sources_map, data_dir, readers) is None, line


def test_engine_edge_cases_claims_locators_collisions_and_caps(tmp_path: Path) -> None:
    import genai_skopje.sql.engine as eng
    from genai_skopje.locators import Cell, Pointer, SheetRow, TableHeader, TableRow
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    # _clean_claim truncation (word boundary & long single word)
    assert eng._clean_claim("alpha beta gamma", 10) == "alpha beta"
    assert eng._clean_claim("superlongwordwithoutspaces", 8) == "superlon"

    # All locator_kind mappings (table_row, pointer, sheet_row, sheet_cell)
    m_tbl = TableMeta("t", "t", "table_row", 1, (ColumnMeta("_row", "INTEGER"),), sheet_name="t")
    assert eng._inner_locator(m_tbl, 3) == TableRow("t", 3)
    assert eng._inner_locator(m_tbl, None) == TableHeader("t")
    m_ptr = TableMeta("p", "p", "pointer", 1, (ColumnMeta("_row", "INTEGER"),), pointer_prefix=("items",))
    assert eng._inner_locator(m_ptr, None) == Pointer(("items",))
    m_pp = TableMeta("pp", "pp", "pointer_prefix", 1, (ColumnMeta("_row", "INTEGER"),), pointer_prefix=("objs",))
    assert eng._inner_locator(m_pp, 5) == Pointer(("objs",))
    m_sr = TableMeta("s", "s", "sheet_row", 1, (ColumnMeta("_row", "INTEGER"),), sheet_name="Sheet1", sample_row=2)
    assert eng._inner_locator(m_sr, 5) == SheetRow("Sheet1", 5)
    assert eng._inner_locator(m_sr, None) == SheetRow("Sheet1", 2)
    m_sc = TableMeta("c", "c", "sheet_cell", 1, (ColumnMeta("_row", "INTEGER"),), sheet_name="S,1", sample_cell="B4")
    assert eng._inner_locator(m_sc, None) == Cell("S,1", "B4")

    # 3-way name collision disambiguation (_2 suffix when alias_table collides)
    t_dup = TableMeta("a", "a", "row", 1, (ColumnMeta("_row", "INTEGER"),))
    fake_src = SourceSql("X", "x.csv", "table", Path("x.sqlite"), (t_dup, t_dup))
    names = [name for *_, name in eng._assign_sql_names([("S1", fake_src)])]
    assert names == ["s1_a", "s1_a_2"]

    data_dir = tmp_path / "data"
    s1 = _src(data_dir, "d.csv", b"k,v\na,1\nb,2\nc,3\nd,4\n", "SRC1")
    with SqlStore(data_dir, load_reader_settings(), load_tool_settings(), tmp_path / "cache") as store:
        mat = store.materialize(s1)
        with SqlSession([("S1", mat)], max_rows=50, timeout_ms=2000) as session:
            # Reading internal _sql_meta is denied; sample_rows(0) returns (); non-int _row falls back to table cite.
            assert session.sample_rows("d", 0) == ()
            assert not session.execute("SELECT * FROM db_0._sql_meta").ok
            assert session.execute("SELECT 'x' AS _row, k FROM d").ok
            # Multiple rows with _row cap at max_row_cites and evidence_lines respects max_citations & unknown source.
            assert session.execute("SELECT _row, k FROM d ORDER BY _row").ok
            assert len(session.evidence_lines({"SRC1": s1}, max_citations=2, max_claim_chars=50)) == 2
            assert session.evidence_lines({}, max_citations=2, max_claim_chars=50) == ()

            # Multiple read-only SELECTs separated by ';' execute cleanly (including escaped quotes inside literals),
            # while >4 statements or any non-SELECT statement is strictly denied!
            multi = session.execute("SELECT COUNT(*) AS n FROM d WHERE k != 'a''b'; SELECT k FROM d WHERE k = 'z';")
            assert multi.ok and multi.columns == ("query_num", "result") and len(multi.rows) == 2
            too_many = session.execute("SELECT 1; SELECT 2; SELECT 3; SELECT 4; SELECT 5;")
            assert not too_many.ok and too_many.error_code == "denied"

            # Query-aware no_such_column hint for _manifest shows exact _manifest columns & metadata note!
            mf_err = session.execute("SELECT nonexistent_col FROM _manifest")
            assert not mf_err.ok and mf_err.error_code == "no_such_column"
            assert "table_name" in mf_err.error_message and "metadata" in mf_err.error_message

    # Query-aware no_such_column hint on table #8 (>6) lists table #8's columns, not just first 6 tables!
    many_srcs = [
        _src(data_dir, f"m_{i:02d}.csv", f"col_{i:02d},v\n1,2\n".encode("utf-8"), f"SM{i:02d}")
        for i in range(1, 9)
    ]
    with SqlStore(data_dir, load_reader_settings(), load_tool_settings(), tmp_path / "cache") as store:
        mats = [(f"S{i}", store.materialize(s)) for i, s in enumerate(many_srcs, start=1)]
        with SqlSession(mats) as session:
            err8 = session.execute("SELECT wrong FROM m_08")
            assert not err8.ok and err8.error_code == "no_such_column"
            assert "m_08(" in err8.error_message and "col_08" in err8.error_message
            # Closest-column suggestion helps repair near-miss column names!
            near = session.execute("SELECT col_080 FROM m_08")
            assert not near.ok and near.error_code == "no_such_column"
            assert "Closest:" in near.error_message and "col_08" in near.error_message


def test_r002_sql_comments_richer_latest_provenance_and_markers_locator_safety(tmp_path: Path) -> None:
    from genai_skopje.locators import format_locator
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    data_dir = tmp_path / "data"
    s1 = _src(data_dir, "sales.csv", b"region,amount\nNorth,10\nSouth,32\n", "S_SALES")
    with SqlStore(data_dir, load_reader_settings(), load_tool_settings(), tmp_path / "cache") as store:
        mat = store.materialize(s1)
        with SqlSession([("S1", mat)]) as session:
            # Semicolons inside -- line comments and /* block comments */ do NOT split the statement!
            q_comment = (
                "-- filter; sum all\n"
                "/* note; do not split */\n"
                "SELECT SUM(amount) AS total FROM sales"
            )
            res = session.execute(q_comment)
            assert res.ok and res.rows == ((42,),)

            # Exploratory query followed by final aggregate updates the provenance claim to the latest SQL result!
            session.execute("SELECT DISTINCT region FROM sales")
            session.execute("SELECT SUM(amount) AS grand_total FROM sales")
            ev = session.evidence_lines({"S_SALES": s1}, max_citations=4, max_claim_chars=120)
            assert len(ev) == 1
            assert "grand_total=42" in ev[0]

    # Markers table provenance uses each row's OWN `sheet` column when selected, and falls back to sample_row otherwise!
    m_mark = TableMeta(
        "markers", "markers", "sheet_row", 2,
        (ColumnMeta("_row", "INTEGER"), ColumnMeta("sheet", "TEXT"), ColumnMeta("marker", "TEXT")),
        sheet_name="Sheet1", sample_row=3,
    )
    from contextlib import closing
    with closing(sqlite3.connect(tmp_path / "m.sqlite")) as c:
        c.execute("CREATE TABLE markers (_row INTEGER, sheet TEXT, marker TEXT)")
        c.execute("INSERT INTO markers VALUES (3, 'Sheet1', '[z]'), (99, 'Sheet2', '[x]')")
        c.commit()
    fake_src = SourceSql("SM", "wb.xlsx", "xlsx", tmp_path / "m.sqlite", (m_mark,))
    with SqlSession([("S1", fake_src)], max_row_cites=1) as session:
        assert session.execute("SELECT _row, sheet, marker FROM markers WHERE _row = 99").ok
        prov = session.provenance()
        assert len(prov) == 1
        assert format_locator(prov[0].locator) == "Sheet2 row 99"
        # Hitting max_row_cites cap cleanly on markers + fallback when sheet not selected
        assert session.execute("SELECT _row, sheet, marker FROM markers ORDER BY _row").ok
        assert session.execute("SELECT COUNT(*) FROM markers").ok
        assert any(format_locator(p.locator) == "Sheet1 row 3" for p in session.provenance())


def test_finding1_latest_first_no_unread_cites_and_no_aliased_row_fabrication(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    s1 = _src(data_dir, "a.csv", b"x\n1\n2\n", "SA")
    s2 = _src(data_dir, "b.csv", b"y\n10\n20\n", "SB")
    with SqlStore(data_dir, load_reader_settings(), load_tool_settings(), tmp_path / "cache") as store:
        m1, m2 = store.materialize(s1), store.materialize(s2)
        # (b) SELECT without reading any table produces ZERO citations (never fabricates unread sources)!
        with SqlSession([("S1", m1), ("S2", m2)]) as session:
            assert session.execute("SELECT 2 + 10 AS total").ok
            assert session.evidence_lines({"SA": s1, "SB": s2}, max_citations=4, max_claim_chars=120) == ()

        # (a) Latest-first: query SA then SB -> max_citations=1 keeps SB (the final answer's source), not SA!
        with SqlSession([("S1", m1), ("S2", m2)]) as session:
            assert session.execute("SELECT SUM(x) FROM a").ok
            assert session.execute("SELECT SUM(y) AS ans FROM b").ok
            ev = session.evidence_lines({"SA": s1, "SB": s2}, max_citations=1, max_claim_chars=120)
            assert len(ev) == 1 and ev[0].startswith("SB |")

        # (c) Aliased `_row` (`SELECT COUNT(*) AS _row`) MUST NOT fabricate `row 2`!
        with SqlSession([("S1", m1)]) as session:
            assert session.execute("SELECT COUNT(*) AS _row FROM a").ok
            ev = session.evidence_lines({"SA": s1}, max_citations=4, max_claim_chars=120)
            assert len(ev) == 1 and "row 2" not in ev[0] and "header" in ev[0]


def test_finding4_and_13_real_workbook_markers_engine_evidence_resolves(tmp_path: Path) -> None:
    import io
    import zipfile
    from genai_skopje.locators import evidence_problem

    def _sheet_xml(rows: list[list[object]]) -> str:
        out = ['<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>']
        for r_idx, r in enumerate(rows, start=1):
            cells = []
            for c_idx, v in enumerate(r):
                ref = f"{chr(65 + c_idx)}{r_idx}"
                if isinstance(v, (int, float)):
                    cells.append(f'<c r="{ref}"><v>{v}</v></c>')
                else:
                    cells.append(f'<c r="{ref}" t="inlineStr"><is><t>{v}</t></is></c>')
            out.append(f'<row r="{r_idx}">{"".join(cells)}</row>')
        out.append("</sheetData></worksheet>")
        return "".join(out)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("xl/workbook.xml",
                    '<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
                    '<sheet name="First" sheetId="1" r:id="rId1"/><sheet name="Second" sheetId="2" r:id="rId2"/></sheets></workbook>')
        zf.writestr("xl/_rels/workbook.xml.rels",
                    '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                    '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
                    '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet2.xml"/></Relationships>')
        zf.writestr("xl/worksheets/sheet1.xml", _sheet_xml([["Region", "Val"], ["North", 10], ["South", "[z]"]]))
        zf.writestr("xl/worksheets/sheet2.xml", _sheet_xml([["Region", "Val"], ["East", 20], ["West", "[x]"]]))

    data_dir = tmp_path / "data"
    readers = load_reader_settings()
    src = _src(data_dir, "wb.xlsx", buf.getvalue(), "SWB")
    with SqlStore(data_dir, readers, load_tool_settings(), tmp_path / "cache") as store:
        mat = store.materialize(src)
        with SqlSession([("S1", mat)]) as session:
            res = session.execute("SELECT _row, sheet, marker FROM markers WHERE marker = '[x]'")
            assert res.ok and res.rows == ((3, "Second", "[x]"),)
            ev = session.evidence_lines({"SWB": src}, max_citations=4, max_claim_chars=120)
            assert len(ev) == 1 and "Second row 3" in ev[0]
            assert evidence_problem(ev[0], {"SWB": src}, data_dir, readers) is None


def test_finding7_and_14_value_bytes_result_bytes_and_bracket_split(tmp_path: Path) -> None:
    import time
    from genai_skopje.sql.engine import _split_statements

    # Finding #14: semicolons inside [brackets] or `backticks` do not split!
    assert len(_split_statements("SELECT [a;b], `c;d` FROM t")) == 1

    data_dir = tmp_path / "data"
    s1 = _src(data_dir, "big.csv", ("k,txt\n" + "\n".join(f"{i},{'x' * 500}" for i in range(40)) + "\n").encode(), "SBIG")
    with SqlStore(data_dir, load_reader_settings(), load_tool_settings(), tmp_path / "cache") as store:
        mat = store.materialize(s1)
        with SqlSession([("S1", mat)], max_rows=50, timeout_ms=2000, max_value_bytes=4096, max_result_bytes=2000) as session:
            # Finding #7a: 300MB printf returns instantly (< 0.5s, NULL under SQLITE_LIMIT_LENGTH) and string growth hits limit!
            t0 = time.monotonic()
            bomb = session.execute("SELECT instr(printf('%.*c', 300000000, 'a'), 'b')")
            assert time.monotonic() - t0 < 0.5
            assert (not bomb.ok) or bomb.rows == ((None,),)
            grow = session.execute(
                "WITH RECURSIVE s(x) AS (SELECT 'aaaaaaaaaa' UNION ALL SELECT x || x FROM s) SELECT MAX(length(x)) FROM s"
            )
            assert not grow.ok and grow.error_code == "limit"

            # Finding #7b: max_result_bytes truncates total result RAM well below 40 rows * 500B!
            capped = session.execute("SELECT k, txt FROM big")
            assert capped.ok and capped.truncated and len(capped.rows) < 10
            # Exercise bytes branch in _row_bytes cleanly
            assert session.execute("SELECT CAST('abc' AS BLOB)").ok


def test_r003_f3_f7_f11_surrogates_zero_row_exploratory_and_bare_row(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    sa = _src(data_dir, "a.csv", b"cat,val\nx,10\ny,20\n", "SA")
    sb = _src(data_dir, "b.csv", b"cat,val\nx,100\ny,200\n", "SB")
    sources = {"SA": sa, "SB": sb}
    with SqlStore(data_dir, load_reader_settings(), load_tool_settings(), tmp_path / "cache") as store:
        ma, mb = store.materialize(sa), store.materialize(sb)
        with SqlSession([("S1", ma), ("S2", mb)]) as sess:
            # F3: lone surrogate in SQL returns clean error, never crashes!
            r_sur = sess.execute("SELECT '\ud83d'")
            assert not r_sur.ok and r_sur.error_code == "syntax"

            # F7: 0-row and all-NULL queries do NOT record provenance or unlock answer!
            assert sess.execute("SELECT * FROM a WHERE 1=0").ok
            assert sess.execute("SELECT SUM(val) FROM a WHERE 1=0").ok
            assert sess.provenance() == ()

            # F7 + R004 #7: exploratory SELECT DISTINCT on `a` is superseded by primary query on `a`,
            # while SELECT DISTINCT on `a` followed by query on `b` preserves BOTH `b` and `a`!
            assert sess.execute("SELECT DISTINCT cat FROM a").ok
            assert len(sess.provenance()) == 1 and sess.provenance()[0].source_id == "SA"
            assert sess.execute("SELECT SUM(val) FROM b").ok
            ev = sess.evidence_lines(sources, max_citations=6, max_claim_chars=200)
            assert [line.split(" |")[0] for line in ev] == ["SB", "SA"]
            assert sess.execute("SELECT _row, val FROM a WHERE cat = 'y'").ok
            ev_sup = sess.evidence_lines(sources, max_citations=6, max_claim_chars=200)
            assert any("row 2" in line for line in ev_sup) and not any("header" in line and line.startswith("SA") for line in ev_sup)

        # F11 + R004 #5/#6: `SELECT _row+1 "_row"`, derived `FROM (SELECT _row+1 AS _row ...)`, cite header, NEVER fake row!
        with SqlSession([("S1", ma)]) as sess2:
            assert sess2.execute('SELECT _row + 1 "_row", val FROM a WHERE _row = 2').ok
            assert sess2.execute("SELECT * FROM (SELECT _row + 1 AS _row, cat FROM a) WHERE cat = 'x'").ok
            assert not sess2.execute("SELECT COUNT(*) AS n, _row FROM a").ok
            ev2 = sess2.evidence_lines(sources, max_citations=6, max_claim_chars=200)
            assert all("row " not in line for line in ev2)


def test_r004_filtered_empty_hints_valid_from_subquery_max_ungrouped_agg_and_linking(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    sp = _src(
        data_dir, "parks.csv",
        b"condition,district,note,park,valid_from,area\n"
        b"good,Centar,short,Gradski Park,2020-01-01,500\n"
        b"fair,Karpos,verylongnotetext_abcdefghijklmnopqrstuvwxyz,Park Karpos,2021-05-10,200\n",
        "SP",
    )
    sz = _src(
        data_dir, "zones.csv",
        b"zone_code,park_ref,label\nZ1,Gradski Park,Zone One\nZ2,Park Karpos,Zone Two\nZ3,Aerodrom,Zone Three\nZ4,Cair,Zone Four\n",
        "SZ",
    )
    sp2 = _src(
        data_dir, "parks_full.csv",
        b"park,area\nGradski Park,500\nPark Karpos,200\nAerodrom,150\nCair,120\n",
        "SP2",
    )
    with SqlStore(data_dir, load_reader_settings(), load_tool_settings(), tmp_path / "cache") as store:
        mp, mz, mp2 = store.materialize(sp), store.materialize(sz), store.materialize(sp2)
        with SqlSession([("S1", mp)], empty_hint_max_chars=12) as sess:
            # R004 #3: WHERE park='gradski park' hints `park` (with 'Gradski Park' first!), NOT condition/district/note!
            r0 = sess.execute("SELECT _row, area FROM parks WHERE park = 'gradski park'")
            assert r0.ok and not r0.rows
            assert "parks.park examples: 'Gradski Park'" in r0.empty_hint
            assert "condition" not in r0.empty_hint and "district" not in r0.empty_hint
            # R004 #3: numeric filter `WHERE area > 1000` produces NO spurious TEXT column hint!
            r_num = sess.execute("SELECT * FROM parks WHERE area > 1000")
            assert r_num.ok and not r_num.rows and r_num.empty_hint == ""
            # R004 #3: truncated hint values carry explicit '…' suffix!
            r_tr = sess.execute("SELECT * FROM parks WHERE note = 'missing'")
            assert "…" in r_tr.empty_hint

            # R004 #6: `valid_from` + `_row` + `WHERE area = (SELECT MAX(area) FROM parks)` cites exact row 1!
            r_ok = sess.execute("SELECT valid_from, _row, park FROM parks WHERE area = (SELECT MAX(area) FROM parks)")
            assert r_ok.ok and r_ok.rows == (("2020-01-01", 1, "Gradski Park"),)
            ev = sess.evidence_lines({"SP": sp}, max_citations=4, max_claim_chars=120)
            assert len(ev) == 1 and "row 1" in ev[0]

            # Ungrouped aggregate guard + SQLite error hints
            r_ug = sess.execute("SELECT park, SUM(area) FROM parks")
            assert not r_ug.ok and r_ug.error_code == "ungrouped_aggregate"
            r_na = sess.execute("SELECT SUM(area / SUM(area)) FROM parks")
            assert not r_na.ok and "Nested aggregates" in r_na.error_message
            r_cast = sess.execute("SELECT CAST(area) FROM parks")
            assert not r_cast.ok and "CAST requires AS" in r_cast.error_message

        # Cell-value linking + differing-column foreign-key alignment
        with SqlSession([("S1", mp2), ("S2", mz)], join_min_shared=3, join_min_overlap=0.5) as sess_join:
            links = sess_join.link_values_and_joins(sess_join.tables, "What is the area of Gradski Park in Zone One?")
            assert "Gradski Park" in links and "Zone One" in links
            assert "parks_full.park <-> zones.park_ref" in links


def test_r005_aliased_derived_row_selective_unicode_linking_ungrouped_agg_and_gtfs_views(tmp_path: Path) -> None:
    import io
    import zipfile
    from genai_skopje.sql.engine import _extract_filter_predicates, fold_latin_accents

    # 1. Latin-only accent folding preserves Macedonian Ѓ/Ќ distinct from Г/К!
    assert fold_latin_accents("Ѓорче Петров") != fold_latin_accents("Горче Петров")
    assert fold_latin_accents("Ќерамидница") != fold_latin_accents("Керамидница")
    assert fold_latin_accents("Park Čair") == "park cair"

    # 2. _extract_filter_predicates stops at GROUP BY and resumes at HAVING
    idents, lits = _extract_filter_predicates("SELECT g, COUNT(*) FROM t WHERE cat = 'x' GROUP BY g HAVING COUNT(*) > 1")
    assert "cat" in idents and "g" not in idents and lits == ["x"]

    data_dir = tmp_path / "data"
    # Probe #1 + #4 table
    sa = _src(data_dir, "a.csv", b"cat,val\nx,10\ny,20\n", "SA")
        # Probe #2 + #3 table: 'Total' in name & type, '100' in code, '1912/A1' digit-prefix code, 'Park' in type!
    sp = _src(
        data_dir, "green.csv",
        (
            "name,type,area,code,opstina\n"
            "Total,Total,500,999,Сите\n"
            "Градски парк,Park,150,100,Центар\n"
            "Park Čair,Park,80,1912/A1,Чаир\n"
            "Vodno,Forest,300,102,Карпош\n"
        ).encode("utf-8"),
        "SG",
    )
    # Integer same-column-name foreign keys (`num_acc`)
    fk1 = _src(data_dir, "acc.csv", "\n".join(["num_acc,lum", *(f"{1000 + i},1" for i in range(8))]).encode(), "SF1")
    fk2 = _src(data_dir, "veh.csv", "\n".join(["num_acc,catv", *(f"{1000 + i},7" for i in range(8))]).encode(), "SF2")

    # GTFS ZIP with >24h times, calendar weekday schedule, and calendar_dates +/- exceptions
    gtfs_buf = io.BytesIO()
    with zipfile.ZipFile(gtfs_buf, "w") as zf:
        zf.writestr("routes.txt", "route_id,route_short_name,route_long_name,route_type\nR1,22A,Centar - Gjorce,3\n")
        zf.writestr(
            "calendar.txt",
            "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            "WKD,1,1,1,1,1,0,0,20240506,20240512\n",
        )
        zf.writestr(
            "calendar_dates.txt",
            "service_id,date,exception_type\n"
            "WKD,20240507,2\n"
            "HOL,20240511,1\n",
        )
        zf.writestr("stops.txt", "stop_id,stop_name,stop_lat,stop_lon\nS1,Rekord,41.996,21.431\nS2,Gjorce,42.007,21.354\n")
        zf.writestr("trips.txt", "route_id,service_id,trip_id,trip_headsign\nR1,WKD,T1,Gjorce\nR1,HOL,T2,Gjorce Night\n")
        zf.writestr(
            "stop_times.txt",
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            "T1,08:00:00,08:01:00,S1,1\n"
            "T1,08:25:00,08:25:00,S2,2\n"
            "T2,25:15:00,25:16:00,S1,1\n",
        )
    s_gtfs = _src(data_dir, "gtfs.zip", gtfs_buf.getvalue(), "SGTFS")

    with SqlStore(data_dir, load_reader_settings(), load_tool_settings(), tmp_path / "cache") as store:
        ma, mp, mfk1, mfk2, mgtfs = (
            store.materialize(sa), store.materialize(sp),
            store.materialize(fk1), store.materialize(fk2), store.materialize(s_gtfs),
        )

        # Finding #1: Aliased derived table `FROM (SELECT _row + 1 AS _row, cat FROM a) t WHERE cat = 'x'`
        # MUST cite header, NEVER shifted row 2!
        with SqlSession([("S1", ma)]) as sess1:
            assert sess1.execute("SELECT * FROM (SELECT _row + 1 AS _row, cat FROM a) t WHERE cat = 'x'").ok
            assert sess1.execute("SELECT * FROM (SELECT _row + 1 AS _row, cat FROM a) AS sub WHERE cat = 'x'").ok
            ev1 = sess1.evidence_lines({"SA": sa}, max_citations=6, max_claim_chars=120)
            assert len(ev1) == 1 and "header" in ev1[0] and "row 2" not in ev1[0]

            # Finding #4: Valid SQLite MIN/MAX bare-column idiom, OVER w / WINDOW, NULL & 1e3 constants PASS;
            # `SELECT cat || COUNT(*), 1` is REJECTED with `ORDER BY ... LIMIT 1` suggestion!
            r_max = sess1.execute("SELECT cat, MAX(val) FROM a")
            assert r_max.ok and r_max.rows == (("y", 20),)
            r_win = sess1.execute("SELECT cat, SUM(val) OVER w FROM a WINDOW w AS (ORDER BY _row)")
            assert r_win.ok and r_win.rows == (("x", 10), ("y", 30))
            r_null = sess1.execute("SELECT NULL AS n, SUM(val) FROM a")
            assert r_null.ok and r_null.rows == ((None, 30),)
            r_sci = sess1.execute("SELECT COUNT(*) AS n, 1e3 FROM a")
            assert r_sci.ok and r_sci.rows == ((2, 1000.0),)
            r_concat = sess1.execute("SELECT cat || COUNT(*), 1 FROM a")
            assert not r_concat.ok and r_concat.error_code == "ungrouped_aggregate"
            assert "ORDER BY" in r_concat.error_message
            r_incomp = sess1.execute("SELECT SUM(val + SUM(val) FROM a")
            assert not r_incomp.ok and "Unbalanced parentheses" in r_incomp.error_message

        # Findings #2 & #3: Selective linking + digit-prefix code `1912/A1` + Cyrillic & Latin accent folding!
        with SqlSession([("S1", mp)]) as sess_link:
            l_en = sess_link.link_values_and_joins(
                sess_link.tables, "What is the total area of parks larger than 100 hectares in zone 1912/A1?"
            )
            assert "type = 'Park'" in l_en and "code = '1912/A1'" in l_en
            assert "'Total'" not in l_en and "'100'" not in l_en
            assert "Candidate filter values:" in l_en

            l_mk = sess_link.link_values_and_joins(
                sess_link.tables, "Колкава е површината на Градски парк и Park Cair во Центар?"
            )
            assert "'Градски парк'" in l_mk and "'Park Čair'" in l_mk and "'Центар'" in l_mk

        # Value linking toggle off (`value_linking=False`) + same-name INTEGER foreign keys (`num_acc`)
        with SqlSession([("S1", mfk1), ("S2", mfk2)], value_linking=False, join_min_shared=6) as sess_fk:
            per_t, fk_txt = sess_fk.link_values_by_table(sess_fk.tables, "How many vehicles in accidents?")
            assert per_t == {}
            assert "acc.num_acc <-> veh.num_acc" in fk_txt

        # GTFS helper views + >24h time_to_sec + verified GTFS member provenance!
        with SqlSession([("S1", mgtfs)]) as sess_g:
            hv_names = [v[0] for v in sess_g.helper_views]
            assert "gtfs_active_services" in hv_names and "gtfs_trip_stops" in hv_names
            # WKD runs Mon..Fri (5 days) minus 2024-05-07 (exception 2) = 4 days; HOL added on 2024-05-11 = 1 day!
            r_act = sess_g.execute(
                "SELECT service_id, COUNT(*) FROM gtfs_active_services GROUP BY service_id ORDER BY service_id"
            )
            assert r_act.ok and r_act.rows == (("HOL", 1), ("WKD", 4))
            assert sess_g.execute("SELECT service_id FROM gtfs_active_services WHERE service_date = 20240506").rows == (("WKD",),)
            assert sess_g.execute("SELECT service_id FROM gtfs_active_services WHERE service_date = '20240506'").rows == (("WKD",),)
            r_ts = sess_g.execute(
                "SELECT route_short_name, stop_name, arrival_time_sec, time_to_sec('25:15:00') "
                "FROM gtfs_trip_stops WHERE trip_id = 'T2'"
            )
            assert r_ts.ok and r_ts.rows == (("22A", "Rekord", 90900, 90900),)
            ev_g = sess_g.evidence_lines({"SGTFS": s_gtfs}, max_citations=6, max_claim_chars=120)
            assert any("stop_times.txt" in line or "trips.txt" in line for line in ev_g)


def test_r006_join_alias_hints_ambiguous_cols_empty_join_and_leading_zero_fks(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    s_con = _src(
        data_dir, "contracts.csv",
        (
            "id,sup_code,amount,region\n"
            + "\n".join(f"{i},00{10 + i},{100 * i},North" for i in range(1, 8))
            + "\n8,N/A,800,South\n"
        ).encode(),
        "SC",
    )
    s_sup = _src(
        data_dir, "suppliers.csv",
        ("id,sup_code,status,city\n" + "\n".join(f"{10 + i},{10 + i},Active,Skopje" for i in range(1, 8)) + "\n99,X9,Closed,Bitola\n").encode(),
        "SS",
    )
    s_lot = _src(
        data_dir, "lots.csv",
        "lot_id,contract_id,tier\n1,101,Gold\n2,102,Silver\n".encode(),
        "SL",
    )
    with SqlStore(data_dir, load_reader_settings(), load_tool_settings(), tmp_path / "cache") as store:
        mc, ms, ml = store.materialize(s_con), store.materialize(s_sup), store.materialize(s_lot)
        with SqlSession([("S1", mc), ("S2", ms), ("S3", ml)], join_min_shared=5, empty_hint_max_tables=3) as sess:
            # 1a. Declared alias `c` with column belonging to `suppliers` (`s`) — NEVER say undeclared prefix!
            r_wrong_tbl = sess.execute(
                "SELECT c.status FROM contracts c JOIN suppliers s ON CAST(c.sup_code AS INTEGER) = CAST(s.sup_code AS INTEGER)"
            )
            assert not r_wrong_tbl.ok and r_wrong_tbl.error_code == "no_such_column"
            assert "undeclared table prefix" not in r_wrong_tbl.error_message
            assert "'c' refers to 'contracts' which has no 'status'" in r_wrong_tbl.error_message
            assert "use 's.status'" in r_wrong_tbl.error_message

            # 1b. Table name used after table was aliased (`SELECT contracts.amount FROM contracts c`)
            r_al = sess.execute("SELECT contracts.amount FROM contracts c")
            assert not r_al.ok and "Table 'contracts' is aliased as 'c'; write 'c.amount'" in r_al.error_message

            # 1c. Undeclared prefix in multi-table join suggests declared alias (`use 's.status'`)
            r_undec = sess.execute("SELECT x.status FROM contracts c JOIN suppliers AS s ON c.id = s.id")
            assert not r_undec.ok and "not a declared table/alias; use 's.status'" in r_undec.error_message

            # 2a. Ambiguous column lists exact table/alias qualifiers (`c.id or s.id`)
            r_amb = sess.execute("SELECT id FROM contracts c JOIN suppliers s ON c.id = s.id")
            assert not r_amb.ok and "Qualify 'id' with its table/alias (c.id or s.id)" in r_amb.error_message

            # 2b. Derived-table ambiguous column fallback hint
            r_amb_sub = sess.execute("SELECT k FROM (SELECT 1 AS k) a JOIN (SELECT 1 AS k) b ON 1=1")
            assert not r_amb_sub.ok and "alias.column_name" in r_amb_sub.error_message

            # 3. 3-table 0-row JOIN hints INTEGER join keys + per-column string literals across all 3 tables!
            r_emp = sess.execute(
                "SELECT c.amount FROM contracts c "
                "JOIN suppliers s ON c.id = s.id "
                "JOIN lots l ON c.id = l.contract_id "
                "WHERE c.region = 'north' AND s.city LIKE '%bitola%'"
            )
            assert r_emp.ok and not r_emp.rows
            assert "contracts.id examples:" in r_emp.empty_hint
            assert "lots.contract_id examples:" in r_emp.empty_hint
            assert "suppliers.city examples: 'Bitola'" in r_emp.empty_hint

            # 4. Leading-zero normalized foreign-key discovery (`'0011'` <-> `'11'`)
            _, fk_txt = sess.link_values_by_table([sess.tables[0], sess.tables[1]], "Total amount for active suppliers?")
            assert "contracts.sup_code <-> suppliers.sup_code" in fk_txt
            assert "CAST(contracts.sup_code AS INTEGER) = CAST(suppliers.sup_code AS INTEGER)" in fk_txt


def test_r006_engine_sql_parsers_gtfs_variants_linking_and_provenance_branches(
    tmp_path: Path, monkeypatch,
) -> None:
    import io
    import sqlite3
    import zipfile
    import genai_skopje.sql.engine as eng

    # 1. SQL tokenizers, quote/bracket unquoting, comment stripping, item analysis, and candidate extraction
    assert eng._stem_word("buses") == "bus"
    assert eng._unquote_sql_ident('"a""b"') == 'a"b'
    assert eng._unquote_sql_ident("`a``b`") == "a`b"
    assert eng._unquote_sql_ident("[ab]") == "ab"
    stripped = eng._strip_sql_comments("SELECT [a--b], 'it''s', \"q\"\"x\" /* blk */ -- line\nFROM t")
    assert "blk" not in stripped and "[a--b]" in stripped
    assert eng._split_select_from("SELECT [a,b], 'x''y' FROM t") == (["[a,b]", "'x''y'"], " t")
    assert eng._split_select_from("SELECT 1") is None
    assert "[x]" not in eng._top_level_text("WHERE [x] = 'a''b' AND (1=1)")
    masked = eng._mask_strings_and_subqueries("SELECT [c], \"d\"\"e\", 'a''b', (SELECT [x], 'y''z', (1) FROM a)")
    assert "'s'" in masked and masked.endswith("0")
    aggs, bare = eng._analyze_select_item(
        "[col] + \"q\"\"c\" + 's''s' + SUM(v) FILTER (WHERE v > 0) + ROW_NUMBER() OVER (ORDER BY v)"
    )
    assert aggs == [("sum", "v")] and bare is True
    assert eng._analyze_select_item("'a''b'")[1] is False
    assert not eng._has_bare_row_select("VALUES (1)", ("_row",))
    assert not eng._has_bare_row_select("SELECT _row FROM b", ("_row",), expected_table="a")
    assert not eng._has_bare_row_select("SELECT _row FROM a join", ("_row",))
    assert not eng._has_bare_row_select("SELECT _row FROM a WHERE x = 1 GROUP BY _row", ("_row",))
    p_ids, p_lits = eng._extract_filter_predicates("SELECT * FROM a WHERE \"c\"\"1\" = 'it''s' AND [c2] = (1 + 2)")
    assert 'c"1' in p_ids and "c2" in p_ids and p_lits == ["it's"]
    assert eng._extract_col_literals("SELECT * FROM a WHERE x LIKE '%'") == {}
    assert eng._extract_table_aliases("SELECT * FROM") == []
    assert eng._extract_table_aliases("SELECT * FROM WHERE") == []
    assert eng._clean_claim("x" * 30, 10) == "x" * 10
    hi_c, lo_c = eng._extract_question_candidates(
        '"Green Zone" 2023 2024 100m alpha beta gamma delta', max_cands=2,
    )
    assert len(hi_c) <= 2 and len(lo_c) <= 2
    assert "AS TEXT" in eng._idx_join_on("a.k", "INTEGER", "b.k", "TEXT")
    assert "AS INTEGER" in eng._idx_join_on("a.k", "TEXT", "b.k", "INTEGER")
    assert eng._idx_join_on("a.k", "INTEGER", "b.k", "REAL").startswith("CAST(")

    # 2. Loose GTFS calendar-only + second GTFS group (calendar_dates-only & non-HMS stop_times)
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    s_cal_loose = _src(
        data_dir, "calendar.csv",
        b"service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n1,1,1,1,1,1,0,0,20240506,20240507\n",
        "SCAL",
    )
    z2 = io.BytesIO()
    with zipfile.ZipFile(z2, "w") as zf:
        zf.writestr("calendar_dates.txt", "service_id,date,exception_type\n9,20240511,1\n")
        zf.writestr("trips.txt", "trip_id,direction_id\nT1,0\n")
        zf.writestr("stop_times.txt", "trip_id,stop_id,arrival_time\nT1,S1,8:05\n")
    s_gtfs2 = _src(data_dir, "gtfs2.zip", z2.getvalue(), "SG2")

    # 3. Value linking: probe_forms on larger table, multi-col OR dedup (with feature_id), stem match, & _block linking
    s_probe = _src(
        data_dir, "probe.csv",
        ("feature_id,c1,c2,kind,status\n"
         + "\n".join(f"F{i},Other{i},Other{i},car,Open{i}" for i in range(5))
         + "\nTargetCode,TargetCode,TargetCode,bus,Open5\n").encode(),
        "SPR",
    )
    s_probe2 = _src(
        data_dir, "probe2.csv",
        ("id,status\n" + "\n".join(f"{10 + i},Open{i}" for i in range(6)) + "\n").encode(),
        "SPR2",
    )
    # Workbook with 2 blocks ("Schools - North", "Homes - South") AND 2 markers on the same row (`_push` dedup!)
    wb_buf = io.BytesIO()
    with zipfile.ZipFile(wb_buf, "w") as zf:
        zf.writestr("xl/workbook.xml",
                    '<?xml version="1.0" encoding="UTF-8"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
                    'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>'
                    '<sheet name="S1" sheetId="1" r:id="rId1"/></sheets></workbook>')
        zf.writestr("xl/_rels/workbook.xml.rels",
                    '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                    '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/></Relationships>')
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<?xml version="1.0" encoding="UTF-8"?><worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>'
            '<row r="1"><c r="A1" t="inlineStr"><is><t>North</t></is></c><c r="B1" t="inlineStr"><is><t>V1</t></is></c><c r="C1" t="inlineStr"><is><t>V2</t></is></c></row>'
            '<row r="2"><c r="A2" t="inlineStr"><is><t>R1</t></is></c><c r="B2"><v>10</v></c><c r="C2"><v>20</v></c></row>'
            '<row r="3"><c r="A3" t="inlineStr"><is><t>R2</t></is></c><c r="B3" t="inlineStr"><is><t>[z]</t></is></c><c r="C3" t="inlineStr"><is><t>[x]</t></is></c></row>'
            '<row r="5"><c r="A5" t="inlineStr"><is><t>South</t></is></c><c r="B5" t="inlineStr"><is><t>V1</t></is></c><c r="C5" t="inlineStr"><is><t>V2</t></is></c></row>'
            '<row r="6"><c r="A6" t="inlineStr"><is><t>R1</t></is></c><c r="B6"><v>30</v></c><c r="C6"><v>40</v></c></row>'
            '</sheetData></worksheet>',
        )
    s_wb = _src(data_dir, "blk.xlsx", wb_buf.getvalue(), "SWB2")

    eng._extract_filter_predicates("SELECT '' AS e, \"\" AS q WHERE x = '' AND \"\" = 1 AND 'unclosed")
    eng._extract_filter_predicates("SELECT * WHERE [unclosed")

    with SqlStore(data_dir, readers, tools, None) as store:
        m_cal = store.materialize(s_cal_loose)
        m_g2 = store.materialize(s_gtfs2)
        m_pr = store.materialize(s_probe)
        m_pr2 = store.materialize(s_probe2)
        m_wb = store.materialize(s_wb)

        with SqlSession([("G1", m_cal), ("G2", m_g2)], empty_hint_max_tables=0) as sess_g:
            vnames = [v[0] for v in sess_g.helper_views]
            assert "g1_gtfs_active_services" in vnames and "g2_gtfs_active_services" in vnames
            assert sess_g.execute("SELECT COUNT(*) FROM g1_gtfs_active_services").rows == ((2,),)
            assert sess_g.execute("SELECT COUNT(*) FROM g2_gtfs_active_services").rows == ((1,),)
            assert sess_g.execute("SELECT arrival_time_sec FROM g2_gtfs_trip_stops").rows == ((None,),)
            err_hv = sess_g.execute("SELECT nope FROM g2_gtfs_trip_stops")
            assert not err_hv.ok and "g2_gtfs_trip_stops(" in err_hv.error_message
            assert sess_g.execute("SELECT * FROM calendar WHERE service_id = 999").empty_hint == ""
            assert sess_g._authorizer(sqlite3.SQLITE_READ, None, None, None, None) == sqlite3.SQLITE_OK
            assert sess_g.link_values_by_table([], "q") == ({}, "")

        # Deterministic VM-step budget exhaustion inside link_values_by_table & _empty_result_hint error resilience
        with SqlSession(
            [("S1", m_pr), ("S2", m_pr2), ("S3", m_wb)],
            timeout_ms=-1, progress_steps=1, link_max_vm_steps=1, join_min_shared=4,
        ) as sess_to:
            assert sess_to.link_values_by_table(sess_to.tables, "TargetCode in North") == ({}, "")
            sess_to._current_read = [eng.SessionTable("missing_tbl", "S1", "SPR", "probe.csv", m_pr.tables[0])]
            assert sess_to._empty_result_hint("SELECT * FROM missing_tbl WHERE c1 = 'x'") == ""

        monkeypatch.setattr(eng, "_LINK_DISTINCT_CAP", 3)
        monkeypatch.setattr(eng, "_LINK_MAX_VALS_PER_COL", 1)
        with SqlSession([("S1", m_pr), ("S2", m_pr2), ("S3", m_wb)], link_max_cols=1, join_min_shared=4) as sess_l:
            per_t, fk_s = sess_l.link_values_by_table(sess_l.tables, "Buses TargetCode North?")
            assert "(c1 = 'TargetCode' OR c2 = 'TargetCode')" in per_t["probe"]
            assert "_block = 'North'" in per_t["s1"]
            assert "status" not in fk_s
            # Single-table undeclared prefix, missing column on declared alias, self-join ambiguous, & plain syntax error
            assert "write 'c1' directly" in sess_l.execute("SELECT x.c1 FROM probe").error_message
            e_pal = sess_l.execute("SELECT p.zzz FROM probe p")
            assert e_pal.error_code == "no_such_column" and "not a declared" not in e_pal.error_message
            e_und = sess_l.execute("SELECT x.zzz FROM probe")
            assert e_und.error_code == "no_such_column" and "probe(" in e_und.error_message
            e_amb_s = sess_l.execute("SELECT status FROM probe JOIN probe JOIN s1 ON 1=1")
            assert "Qualify the column with its table or alias name" in e_amb_s.error_message
            e_syn = sess_l.execute("SELECT FROM probe")
            assert e_syn.error_code == "syntax" and "syntax error" in e_syn.error_message
            # _empty_result_hint with numeric filter (no string literal -> target_lit == "")
            r_num_emp = sess_l.execute("SELECT status FROM probe2 WHERE id = 999")
            assert r_num_emp.ok and r_num_emp.rows == () and "probe2.id examples:" in r_num_emp.empty_hint
            # 0-row _block table (`dv is None` branch in _block candidate linking)
            eblk_db = tmp_path / "eblk.sqlite"
            with sqlite3.connect(eblk_db) as ce:
                ce.execute("CREATE TABLE eblk (_row INTEGER, _block TEXT, val INTEGER)")
            eblk_meta = eng.TableMeta("eblk", "Eblk", "sheet_row", 0, m_wb.tables[0].columns[:3])
            with SqlSession([("S4", eng.SourceSql("SEBLK", "e.xlsx", "xlsx", eblk_db, (eblk_meta,)))]) as sess_eb:
                assert sess_eb.link_values_by_table(sess_eb.tables, "North")[0] == {}
            # Same-row markers deduplicate provenance locator via _push, and markers without `sheet` falls back to table!
            assert sess_l.execute("SELECT _row, marker FROM markers").ok
            r_mk = sess_l.execute("SELECT _row, sheet, marker FROM markers")
            assert r_mk.ok and len(r_mk.rows) == 2
            ev_mk = sess_l.evidence_lines({"SWB2": s_wb}, max_citations=5, max_claim_chars=120)
            assert any("S1 row 3" in line for line in ev_mk)


def test_r006_multiblock_candidate_linking_avoids_double_count_in_and_keeps_top_tier(tmp_path: Path) -> None:
    import sqlite3
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    db_p = tmp_path / "blk.sqlite"
    with sqlite3.connect(db_p) as c:
        c.execute('CREATE TABLE energy_blk (_row INTEGER, _block TEXT, row_label TEXT, val INTEGER)')
        c.executemany(
            "INSERT INTO energy_blk VALUES (?, ?, ?, ?)",
            [
                (1, "Helsinki", "Heating", 100),
                (2, "Helsinki (2)", "Residential", 100),
                (3, "Schools - North", "Primary", 30),
                (4, "Homes - North", "Flats", 50),
            ],
        )
    meta = TableMeta(
        "energy_blk", "Energy", "sheet_row", 4,
        (
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("_block", "TEXT", "_block"),
            ColumnMeta("row_label", "TEXT", "row_label"),
            ColumnMeta("val", "INTEGER", "val"),
        ),
    )
    src_b = SourceSql("SEB", "energy.xlsx", "xlsx", db_p, (meta,))
    with SqlSession([("S1", src_b)]) as sess:
        # 1. Specific section + region ("Schools" + "North") picks ONLY top-scoring block 'Schools - North'!
        p1, _ = sess.link_values_by_table(sess.tables, "How much energy in Schools in North?")
        assert p1["energy_blk"] == "_block = 'Schools - North'"

        # 2. Disambiguated twin breakdowns ('Helsinki' & 'Helsinki (2)') MUST NOT emit `_block IN (...)`, `or`, or `|`!
        p2, _ = sess.link_values_by_table(sess.tables, "How much energy in Helsinki?")
        assert "_block IN (" not in p2["energy_blk"] and " or " not in p2["energy_blk"] and "|" not in p2["energy_blk"]
        assert "- _block = 'Helsinki'" in p2["energy_blk"] and "- _block = 'Helsinki (2)'" in p2["energy_blk"]
        assert "separate" in p2["energy_blk"]


def test_r007_pass1_z3_s2_index_order_where_row_sample_incomplete_label_and_settings(tmp_path: Path) -> None:
    from genai_skopje.packing import load_packing_settings
    from genai_skopje.sql.schema import render_schema
    import genai_skopje.sql.store as store_mod

    # С2: zero dataset-specific column names like 'num_acc' in store.py!
    assert "num_acc" not in Path(store_mod.__file__).read_text(encoding="utf-8")

    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()
    # 60 rows: rows 1..10 have zone_id='Z9', district='Zebra'; rows 11..60 have zone_id='A1'/'B2', district='Aerodrom'/'Butel'!
    rows60 = ["zone_id,long_id,item_code,district,val"]
    for i in range(1, 61):
        long_v = "L" * 90 if i == 1 else f"L{i}"
        if i <= 10:
            rows60.append(f"Z9,{long_v},C{i},Zebra,{i}")
        elif i % 2 == 0:
            rows60.append(f"A1,{long_v},C{i},Aerodrom,{i}")
        else:
            rows60.append(f"B2,{long_v},C{i},Butel,{i}")
    s_c = _src(data_dir, "cities.csv", ("\n".join(rows60) + "\n").encode("utf-8"), "SC60")
    with SqlStore(
        data_dir, readers, tools, None, index_min_rows=100, index_max_cols=6, index_large_rows=30, index_large_max_cols=1,
    ) as store:
        mc = store.materialize(s_c)
        with SqlSession([("S1", mc)], distinct_sample_rows=5) as sess:
            # З3a: `SELECT district FROM cities LIMIT 1` preserves CSV row 1 ('Zebra'), NEVER covering-index 'Aerodrom'!
            assert sess.execute("SELECT district FROM cities LIMIT 1").rows == (("Zebra",),)
            # З3d (test for 95ee99b): even on indexed `zone_id`, full distinct_values returns first-appearance ('Z9', 'B2', 'A1')!
            assert sess.distinct_values("cities", "zone_id", max_values=10, sample_rows=None) == ("Z9", "B2", "A1")
            # З3b: sampled distinct_values(sample_rows=10) on indexed `zone_id` reads rows 1..10 ('Z9' ONLY), NOT index ('A1', 'B2', 'Z9')!
            assert sess.distinct_values("cities", "zone_id", max_values=10, sample_rows=10) == ("Z9",)
            # С2: distinct_sample_rows=5 is honored directly in _empty_result_hint (NOT overridden by max(..., 5000))!
            r0 = sess.execute("SELECT val FROM cities WHERE zone_id = 'MISSING'")
            assert "'Z9'" in r0.empty_hint and "'A1'" not in r0.empty_hint
            # З3c: when distinct_sample_rows < row_count, render_schema marks the sampled list as incomplete!
            rs = render_schema(
                sess, "district", packing, max_tokens=2000, sample_rows=1,
                distinct_max_rows=5, distinct_sample_rows=10,
            )
            assert "incomplete" in rs.text and "first 10 of 60 rows" in rs.text


def test_r007_pass1_p1_p3_s4_implicit_agg_aliases_false_seq_fk_and_timeout_determinism(tmp_path: Path) -> None:
    import sqlite3

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()

    # П3 fixtures: parks.id (1..40) + trees.id (1..80) with repeated trees.park_id (1..10)
    parks_csv = "\n".join(["id,park_name", *(f"{i},Park_{i}" for i in range(1, 41))]) + "\n"
    trees_csv = "\n".join(["id,park_id,species", *(f"{i},{(i % 10) + 1},Oak" for i in range(1, 81))]) + "\n"
    s_parks = _src(data_dir, "parks.csv", parks_csv.encode("utf-8"), "SPK")
    s_trees = _src(data_dir, "trees.csv", trees_csv.encode("utf-8"), "STR")
    s_a = _src(data_dir, "a.csv", b"cat,val\nx,10\ny,20\n", "SA2")

    with SqlStore(data_dir, readers, tools, None) as store:
        ma = store.materialize(s_a)
        mpk = store.materialize(s_parks)
        mtr = store.materialize(s_trees)

        # П1: Implicit aliases on aggregate expressions MUST succeed, while real ungrouped columns MUST still fail!
        with SqlSession([("S1", ma)]) as sess_a:
            r1 = sess_a.execute("SELECT SUM(val) total FROM a")
            assert r1.ok and r1.columns == ("total",) and r1.rows == ((30,),)
            r2 = sess_a.execute("SELECT SUM(val) total, COUNT(*) n FROM a")
            assert r2.ok and r2.columns == ("total", "n") and r2.rows == ((30, 2),)
            r3 = sess_a.execute('SELECT COUNT(*) "n" FROM a')
            assert r3.ok and r3.columns == ("n",) and r3.rows == ((2,),)
            r4 = sess_a.execute("SELECT SUM(val)/1e3 km FROM a")
            assert r4.ok and r4.columns == ("km",) and r4.rows == ((0.03,),)
            assert sess_a.execute("SELECT MAX(cat) COLLATE NOCASE FROM a").ok
            r_bad_dist = sess_a.execute("SELECT DISTINCT cat, SUM(val) total FROM a")
            assert not r_bad_dist.ok and r_bad_dist.error_code == "ungrouped_aggregate"
            r_bad_mix = sess_a.execute("SELECT cat, SUM(val) total FROM a")
            assert not r_bad_mix.ok and r_bad_mix.error_code == "ungrouped_aggregate"

        # П3: True FK `parks.id <-> trees.park_id` is emitted; false 1..N PK match `parks.id <-> trees.id` is NOT!
        with SqlSession([("S1", mpk), ("S2", mtr)], join_min_shared=6) as sess_j:
            per_ok, fk_txt = sess_j.link_values_by_table(sess_j.tables, "How many Oak trees in Park_1?")
            assert "Park_1" in per_ok.get("parks", "")
            assert "parks.id <-> trees.park_id" in fk_txt
            assert "parks.id <-> trees.id" not in fk_txt

            # С4: Mid-execution sqlite3 error (after table 1 already matched 'Park_1') discards partial results!
            bad_tbl = type(sess_j.tables[1])(
                "vanished_trees", "S2", mtr.source_id, mtr.original_file, mtr.tables[0],
            )
            assert sess_j.link_values_by_table([sess_j.tables[0], bad_tbl], "How many Oak trees in Park_1?") == ({}, "")


def test_r007_pass2_n1_n2_n3_n5_n7_leading_zeros_blocks_comma_join_and_settings(tmp_path: Path) -> None:
    import sqlite3
    from genai_skopje.answering.config import load_answering_settings
    from genai_skopje.packing import load_packing_settings
    from genai_skopje.sql.schema import render_schema
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    # Н7: settings expose compact_title_chars + key affixes
    ans_cfg = load_answering_settings()
    assert ans_cfg.sql_compact_title_chars == 90
    assert ans_cfg.sql_key_exact_names == ("id",)
    assert "_id" in ans_cfg.sql_key_suffixes and "id_" in ans_cfg.sql_key_prefixes

    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()

    # Н1: districts.district_code '001'..'020' vs inspections.inspection_id 1..80 surrogate MUST NOT match!
    # Even same-named `id` '001'..'020' vs `id` 1..80 dense 1..N surrogates without duplicates MUST NOT match!
    dist_csv = "\n".join(["id,district_code,district_name", *(f"{i:03d},{i:03d},Dist_{i}" for i in range(1, 21))]) + "\n"
    insp_csv = "\n".join(["id,inspection_id,district", *(f"{i},{i},Dist_{(i % 20) + 1}" for i in range(1, 81))]) + "\n"
    s_dist = _src(data_dir, "districts.csv", dist_csv.encode("utf-8"), "SDIST")
    s_insp = _src(data_dir, "inspections.csv", insp_csv.encode("utf-8"), "SINSP")

    # Н5: contracts & suppliers both have `status`
    s_con = _src(data_dir, "contracts.csv", b"id,sup_code,status\n1,0011,Active\n", "SCON")
    s_sup = _src(data_dir, "suppliers.csv", b"id,sup_code,status,city\n1,11,Active,Skopje\n", "SSUP")

    # Н3: `_block` values 'Gas use (2023)' and 'Gas use (2024)' (no base 'Gas use' block!)
    db_g = tmp_path / "gas.sqlite"
    with sqlite3.connect(db_g) as cg:
        cg.execute("CREATE TABLE gas (_row INTEGER, _block TEXT, row_label TEXT, kwh INTEGER)")
        cg.executemany(
            "INSERT INTO gas VALUES (?, ?, ?, ?)",
            [(1, "Gas use (2023)", "Total", 120), (2, "Gas use (2024)", "Total", 140)],
        )
    meta_g = TableMeta(
        "gas", "Gas", "sheet_row", 2,
        (
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("_block", "TEXT", "_block"),
            ColumnMeta("row_label", "TEXT", "row_label"),
            ColumnMeta("kwh", "INTEGER", "kwh"),
        ),
        title="Very long workbook title that exceeds twelve characters",
    )
    src_g = SourceSql("SGAS", "gas.xlsx", "xlsx", db_g, (meta_g,))

    with SqlStore(data_dir, readers, tools, None) as store:
        mdist, minsp = store.materialize(s_dist), store.materialize(s_insp)
        mcon, msup = store.materialize(s_con), store.materialize(s_sup)

        with SqlSession([("S1", mdist), ("S2", minsp)], join_min_shared=6) as sess_d:
            _, fk_d = sess_d.link_values_by_table(sess_d.tables, "How many inspections per district?")
            assert "districts.district_name <-> inspections.district" in fk_d
            assert "inspection_id" not in fk_d and "districts.id <-> inspections.id" not in fk_d

        with SqlSession([("S1", src_g)]) as sess_gas:
            pg, _ = sess_gas.link_values_by_table(sess_gas.tables, "What was Gas use in 2023?")
            assert pg["gas"] == "_block = 'Gas use (2023)'"

        with SqlSession([("S1", mcon), ("S2", msup), ("S3", src_g)]) as sess_cs:
            # Н5a: Comma-JOIN `FROM contracts c, suppliers s, gas g` recognizes aliases `s` and `g`!
            e_comma = sess_cs.execute("SELECT s.kwh FROM contracts c, suppliers s, gas g WHERE c.id = s.id")
            assert not e_comma.ok and "'s' refers to 'suppliers'" in e_comma.error_message and "'g.kwh'" in e_comma.error_message
            # Н5b: Unaliased first table + aliased JOIN `FROM contracts JOIN suppliers s JOIN gas g` recognizes alias `s`!
            e_unaliased = sess_cs.execute("SELECT s.kwh FROM contracts JOIN suppliers s ON contracts.id = s.id JOIN gas g ON 1=1")
            assert not e_unaliased.ok and "'s' refers to 'suppliers'" in e_unaliased.error_message
            # Н5c: Multi-owner column `status` suggests BOTH `'c.status'` and `'s.status'`!
            e_multi = sess_cs.execute("SELECT x.status FROM contracts c, suppliers s")
            assert "'c.status' or 's.status'" in e_multi.error_message
            e_wrong_tbl = sess_cs.execute("SELECT g.status FROM contracts c, suppliers s, gas g")
            assert "'c.status' or 's.status'" in e_wrong_tbl.error_message
            # Н7: compact_title_chars setting controls compact `Other tables:` title truncation!
            rs_ct = render_schema(
                sess_cs, "contracts status", packing, max_tokens=95, sample_rows=1,
                compact_max_cols=0, compact_title_chars=12,
            )
            assert "Very long w…" in rs_ct.text


def test_r007b_ra_gtfs_zero_weekday_placeholder_builds_active_services(tmp_path: Path) -> None:
    import io
    import zipfile

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "calendar.txt",
            "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            "PLACEHOLDER,0,0,0,0,0,0,0,20000101,20991231\n",
        )
        zf.writestr(
            "calendar_dates.txt",
            "service_id,date,exception_type\n"
            "SVC_A,20240511,1\n"
            "SVC_B,20240512,1\n",
        )
    s_gtfs = _src(data_dir, "gtfs_ph.zip", buf.getvalue(), "SGTFS_PH")
    with SqlStore(data_dir, readers, tools, None) as store:
        mg = store.materialize(s_gtfs)
        with SqlSession([("S1", mg)], gtfs_max_span_days=3660) as sess:
            vnames = [v[0] for v in sess.helper_views]
            assert "gtfs_active_services" in vnames
            res = sess.execute("SELECT service_id, service_date FROM gtfs_active_services ORDER BY service_date")
            assert res.ok and res.rows == (("SVC_A", 20240511), ("SVC_B", 20240512))


def test_r007b_ra_gtfs_long_active_span_truncates_and_marks_incomplete(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    s_cal = _src(
        data_dir, "calendar.csv",
        b"service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
        b"WKD,1,1,1,1,1,1,1,20200101,20250101\n",
        "SCAL_LONG",
    )
    with SqlStore(data_dir, readers, tools, None) as store:
        mc = store.materialize(s_cal)
        with SqlSession([("G1", mc)], gtfs_max_span_days=10) as sess:
            assert len(sess.helper_views) == 1
            v_name, _, v_desc = sess.helper_views[0]
            assert v_name == "gtfs_active_services" and "incomplete" in v_desc
            res = sess.execute("SELECT COUNT(*), MIN(service_date), MAX(service_date) FROM gtfs_active_services")
            assert res.ok and res.rows == ((11, 20200101, 20200111),)


def test_r007b_pb_dense_1_to_1_fk_preserved_when_column_references_table(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    d_csv = "\n".join(["id,name", *(f"{i},District_{i}" for i in range(1, 21))]) + "\n"
    s_csv = "\n".join(["district_id,score", *(f"{i},{100 + i}" for i in range(1, 21))]) + "\n"
    s_d = _src(data_dir, "districts.csv", d_csv.encode("utf-8"), "S_PB_D")
    s_s = _src(data_dir, "district_stats.csv", s_csv.encode("utf-8"), "S_PB_S")
    with SqlStore(data_dir, readers, tools, None) as store:
        md, ms = store.materialize(s_d), store.materialize(s_s)
        with SqlSession([("S1", md), ("S2", ms)], join_min_shared=6) as sess:
            _, fk_txt = sess.link_values_by_table(sess.tables, "Highest score district?")
            assert "districts.id <-> district_stats.district_id" in fk_txt


def test_r007b_pb_dense_1_to_1_fk_preserved_for_shared_entity_column_name(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    a_csv = "\n".join(["station_id,reading", *(f"{i},{10 + i}" for i in range(1, 21))]) + "\n"
    b_csv = "\n".join(["station_id,reading", *(f"{i},{20 + i}" for i in range(1, 21))]) + "\n"
    sa = _src(data_dir, "sensors_2023.csv", a_csv.encode("utf-8"), "S_PB2_A")
    sb = _src(data_dir, "sensors_2024.csv", b_csv.encode("utf-8"), "S_PB2_B")
    with SqlStore(data_dir, readers, tools, None) as store:
        ma, mb = store.materialize(sa), store.materialize(sb)
        with SqlSession([("S1", ma), ("S2", mb)], join_min_shared=6) as sess:
            _, fk_txt = sess.link_values_by_table(sess.tables, "Compare 2023 and 2024 readings?")
            assert "sensors_2023.station_id <-> sensors_2024.station_id" in fk_txt


def test_r007b_pb_leading_zero_fk_preserved_for_exact_table_token_reference(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    c_csv = "\n".join(["supplier_id,amount", *(f"00{11 + i},{500 + i}" for i in range(10))]) + "\n"
    s_csv = "\n".join(["id,name", *(f"{11 + i},Supplier_{i}" for i in range(10))]) + "\n"
    sc = _src(data_dir, "contracts.csv", c_csv.encode("utf-8"), "S_PB3_C")
    ss = _src(data_dir, "suppliers.csv", s_csv.encode("utf-8"), "S_PB3_S")
    with SqlStore(data_dir, readers, tools, None) as store:
        mc, ms = store.materialize(sc), store.materialize(ss)
        with SqlSession([("S1", mc), ("S2", ms)], join_min_shared=6) as sess:
            _, fk_txt = sess.link_values_by_table(sess.tables, "Contracts by supplier?")
            assert "contracts.supplier_id <-> suppliers.id" in fk_txt
            assert "leading zeros" in fk_txt


def test_r007b_pg_n1_leading_zero_requires_actual_leading_zeros(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    # Both tables share 6 plain digits ('100'..'105') plus 20 distinct words -> raw overlap 6/26 < 0.30, ZERO leading zeros!
    a_rows = ["mixed_code", *(str(100 + i) for i in range(6)), *(f"Alpha_{i}" for i in range(20))]
    b_rows = ["mixed_code", *(str(100 + i) for i in range(6)), *(f"Beta_{i}" for i in range(20))]
    sa = _src(data_dir, "tab_a.csv", ("\n".join(a_rows) + "\n").encode("utf-8"), "S_PG1_A")
    sb = _src(data_dir, "tab_b.csv", ("\n".join(b_rows) + "\n").encode("utf-8"), "S_PG1_B")
    with SqlStore(data_dir, readers, tools, None) as store:
        ma, mb = store.materialize(sa), store.materialize(sb)
        with SqlSession([("S1", ma), ("S2", mb)], join_min_shared=6) as sess:
            _, fk_txt = sess.link_values_by_table(sess.tables, "Compare tab_a and tab_b?")
            assert "leading zeros" not in fk_txt


def test_r007b_pg_n1_leading_zero_requires_name_affinity(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    # Non-1..N values with duplicates on one side (so dense 1..N filter does NOT apply!) — ONLY name affinity blocks this!
    d_csv = "\n".join(["district_code,label", *(f"00{101 + i},D{i}" for i in range(10))]) + "\n"
    i_csv = "\n".join(["inspection_id,val", *(f"{101 + (i % 10)},{i}" for i in range(20))]) + "\n"
    sd = _src(data_dir, "districts.csv", d_csv.encode("utf-8"), "S_PG2_D")
    si = _src(data_dir, "inspections.csv", i_csv.encode("utf-8"), "S_PG2_I")
    with SqlStore(data_dir, readers, tools, None) as store:
        md, mi = store.materialize(sd), store.materialize(si)
        with SqlSession([("S1", md), ("S2", mi)], join_min_shared=6) as sess:
            _, fk_txt = sess.link_values_by_table(sess.tables, "Inspections by district?")
            assert "districts.district_code <-> inspections.inspection_id" not in fk_txt


def test_r007b_pg_n1_leading_zero_excludes_dense_1_to_n_surrogate(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    # Same column name `id` + real leading zeros `'001'..'010'` vs `1..10`, BOTH unique dense 1..N surrogates!
    p_csv = "\n".join(["id,park", *(f"{i:03d},Park_{i}" for i in range(1, 11))]) + "\n"
    t_csv = "\n".join(["id,tree", *(f"{i},Oak_{i}" for i in range(1, 11))]) + "\n"
    sp = _src(data_dir, "parks.csv", p_csv.encode("utf-8"), "S_PG3_P")
    st = _src(data_dir, "trees.csv", t_csv.encode("utf-8"), "S_PG3_T")
    with SqlStore(data_dir, readers, tools, None) as store:
        mp, mt = store.materialize(sp), store.materialize(st)
        with SqlSession([("S1", mp), ("S2", mt)], join_min_shared=6) as sess:
            _, fk_txt = sess.link_values_by_table(sess.tables, "Trees in parks?")
            assert "parks.id <-> trees.id" not in fk_txt


def test_r007b_pg_n1_leading_zero_ranks_below_raw_exact_join(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    # Raw exact `region` has overlap 0.6; leading-zero `sup_code` has overlap 1.0 -> raw exact MUST rank FIRST!
    c_csv = "\n".join(["sup_code,region", *(f"00{11 + i},R{i}" for i in range(10))]) + "\n"
    s_rows = ["sup_code,region", *(f"{11 + i},{'R' + str(i) if i < 6 else 'X' + str(i)}" for i in range(10))]
    sc = _src(data_dir, "contracts.csv", c_csv.encode("utf-8"), "S_PG4_C")
    ss = _src(data_dir, "suppliers.csv", ("\n".join(s_rows) + "\n").encode("utf-8"), "S_PG4_S")
    with SqlStore(data_dir, readers, tools, None) as store:
        mc, ms = store.materialize(sc), store.materialize(ss)
        with SqlSession([("S1", mc), ("S2", ms)], join_min_shared=6) as sess:
            _, fk_txt = sess.link_values_by_table(sess.tables, "Contracts by supplier?")
            pos_raw = fk_txt.index("contracts.region <-> suppliers.region")
            pos_lz = fk_txt.index("contracts.sup_code <-> suppliers.sup_code")
            assert pos_raw < pos_lz


def test_r007b_pd_empty_hint_max_tables_default_is_2() -> None:
    from genai_skopje.answering.config import load_answering_settings

    assert load_answering_settings().sql_empty_hint_max_tables == 2
    assert SqlSession([]).empty_hint_max_tables == 2


def test_r007b_s4_link_budget_uses_deterministic_vm_steps_not_wall_clock(tmp_path: Path) -> None:
    from genai_skopje.answering.config import load_answering_settings

    assert load_answering_settings().sql_link_max_vm_steps == 50000000
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    sp = _src(data_dir, "parks.csv", b"name,area\nGradski Park,150\nVodno,300\n", "S_S4_P")
    with SqlStore(data_dir, readers, tools, None) as store:
        mp = store.materialize(sp)
        # Even with wall-clock timeout_ms=-1, deterministic VM-step budget succeeds!
        with SqlSession([("S1", mp)], timeout_ms=-1, progress_steps=1, link_max_vm_steps=500000) as sess_ok:
            per_t, _ = sess_ok.link_values_by_table(sess_ok.tables, "Area of Gradski Park?")
            assert "Gradski Park" in per_t.get("parks", "")
        # Tiny deterministic VM-step budget aborts cleanly and discards all partial results!
        with SqlSession([("S1", mp)], timeout_ms=5000, progress_steps=1, link_max_vm_steps=1) as sess_cut:
            assert sess_cut.link_values_by_table(sess_cut.tables, "Area of Gradski Park?") == ({}, "")


def test_r007b_minor10_multiblock_hint_uses_multiline_list_without_pipe(tmp_path: Path) -> None:
    import sqlite3
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    db_p = tmp_path / "blk10.sqlite"
    with sqlite3.connect(db_p) as c:
        c.execute("CREATE TABLE energy_blk (_row INTEGER, _block TEXT, row_label TEXT, val INTEGER)")
        c.executemany(
            "INSERT INTO energy_blk VALUES (?, ?, ?, ?)",
            [(1, "Helsinki", "Heating", 100), (2, "Helsinki (2)", "Residential", 100)],
        )
    meta = TableMeta(
        "energy_blk", "Energy", "sheet_row", 2,
        (
            ColumnMeta("_row", "INTEGER", "_row"),
            ColumnMeta("_block", "TEXT", "_block"),
            ColumnMeta("row_label", "TEXT", "row_label"),
            ColumnMeta("val", "INTEGER", "val"),
        ),
    )
    src_b = SourceSql("SEB10", "energy.xlsx", "xlsx", db_p, (meta,))
    with SqlSession([("S1", src_b)]) as sess:
        p, _ = sess.link_values_by_table(sess.tables, "How much energy in Helsinki?")
        hit = p["energy_blk"]
        assert "|" not in hit and " or " not in hit and "_block IN (" not in hit
        assert "\n    - _block = 'Helsinki'\n    - _block = 'Helsinki (2)'" in hit


def test_r008_fix1_rejects_sup_id_vs_super_id_false_join(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    a_csv = "\n".join(["sup_id,x", *(f"{i},A{i}" for i in range(1, 21))]) + "\n"
    b_csv = "\n".join(["super_id,y", *(f"{i},B{i}" for i in range(1, 21))]) + "\n"
    sa = _src(data_dir, "tab_a.csv", a_csv.encode("utf-8"), "S_F1_A")
    sb = _src(data_dir, "tab_b.csv", b_csv.encode("utf-8"), "S_F1_B")
    with SqlStore(data_dir, readers, tools, None) as store:
        with SqlSession([("S1", store.materialize(sa)), ("S2", store.materialize(sb))], join_min_shared=6) as sess:
            _, fk_txt = sess.link_values_by_table(sess.tables, "Compare tab_a and tab_b")
            assert "sup_id <-> tab_b.super_id" not in fk_txt


def test_r008_fix1_rejects_cat_id_vs_cattle_id_false_join(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    a_csv = "\n".join(["cat_id,name", *(f"{i},Cat{i}" for i in range(1, 21))]) + "\n"
    b_csv = "\n".join(["id,breed", *(f"{i},Cow{i}" for i in range(1, 21))]) + "\n"
    sa = _src(data_dir, "cats.csv", a_csv.encode("utf-8"), "S_F1_CAT")
    sb = _src(data_dir, "cattle.csv", b_csv.encode("utf-8"), "S_F1_COW")
    with SqlStore(data_dir, readers, tools, None) as store:
        with SqlSession([("S1", store.materialize(sa)), ("S2", store.materialize(sb))], join_min_shared=6) as sess:
            _, fk_txt = sess.link_values_by_table(sess.tables, "Compare cats and cattle")
            assert "cats.cat_id <-> cattle.id" not in fk_txt


def test_r008_fix1_rejects_con_id_vs_concerts_id_false_join(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    a_csv = "\n".join(["con_id,vendor", *(f"{i},V{i}" for i in range(1, 21))]) + "\n"
    b_csv = "\n".join(["id,band", *(f"{i},Band{i}" for i in range(1, 21))]) + "\n"
    sa = _src(data_dir, "contracts.csv", a_csv.encode("utf-8"), "S_F1_CON")
    sb = _src(data_dir, "concerts.csv", b_csv.encode("utf-8"), "S_F1_GIG")
    with SqlStore(data_dir, readers, tools, None) as store:
        with SqlSession([("S1", store.materialize(sa)), ("S2", store.materialize(sb))], join_min_shared=6) as sess:
            _, fk_txt = sess.link_values_by_table(sess.tables, "Compare contracts and concerts")
            assert "contracts.con_id <-> concerts.id" not in fk_txt


def test_r008_fix1_rejects_district_code_vs_district_inspections_inspection_id_false_join(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    d_csv = "\n".join(["district_code,label", *(f"{i:03d},D{i}" for i in range(1, 15))]) + "\n"
    i_csv = "\n".join(["inspection_id,status", *(f"{i},OK" for i in range(1, 15))]) + "\n"
    sd = _src(data_dir, "districts.csv", d_csv.encode("utf-8"), "S_F1_DIST")
    si = _src(data_dir, "district_inspections.csv", i_csv.encode("utf-8"), "S_F1_INSP")
    with SqlStore(data_dir, readers, tools, None) as store:
        with SqlSession([("S1", store.materialize(sd)), ("S2", store.materialize(si))], join_min_shared=6) as sess:
            _, fk_txt = sess.link_values_by_table(sess.tables, "Inspections per district")
            assert "districts.district_code <-> district_inspections.inspection_id" not in fk_txt


def test_r008_fix2_where_gt_limit_1_preserves_file_order_not_covering_index(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    rows = ["stop_code,stop_name", "Z999,FirstInFile", *(f"S{i:03d},Mid_{i}" for i in range(1, 20)), "A001,LastInFile"]
    s_st = _src(data_dir, "stops.csv", ("\n".join(rows) + "\n").encode("utf-8"), "S_F2_GT")
    with SqlStore(data_dir, readers, tools, None, index_min_rows=5) as store:
        with SqlSession([("S1", store.materialize(s_st))]) as sess:
            res = sess.execute("SELECT stop_code FROM stops WHERE stop_code > '' LIMIT 1")
            assert res.ok and res.rows == (("Z999",),)


def test_r008_fix2_where_in_limit_1_preserves_file_order_not_alphabetical(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    rows = ["stop_code,stop_name", "Z999,First", "S500,Second", "B002,Third", "A001,Fourth", "M100,Fifth", "C300,Sixth"]
    s_st = _src(data_dir, "stops.csv", ("\n".join(rows) + "\n").encode("utf-8"), "S_F2_IN")
    with SqlStore(data_dir, readers, tools, None, index_min_rows=5) as store:
        with SqlSession([("S1", store.materialize(s_st))]) as sess:
            res = sess.execute("SELECT stop_code FROM stops WHERE stop_code IN ('A001', 'B002', 'S500') LIMIT 1")
            assert res.ok and res.rows == (("S500",),)


def test_r008_fix2_where_like_limit_1_preserves_file_order_not_alphabetical(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    rows = ["stop_code,stop_name", "Z999,First", "S900,FirstS", "S100,SecondS", "S050,ThirdS", "A001,Fifth", "B002,Sixth"]
    s_st = _src(data_dir, "stops.csv", ("\n".join(rows) + "\n").encode("utf-8"), "S_F2_LK")
    with SqlStore(data_dir, readers, tools, None, index_min_rows=5) as store:
        with SqlSession([("S1", store.materialize(s_st))]) as sess:
            res = sess.execute("SELECT stop_code FROM stops WHERE stop_code LIKE 'S%' LIMIT 1")
            assert res.ok and res.rows == (("S900",),)


def test_r008_fix3_execute_uses_deterministic_vm_steps_not_wall_clock(tmp_path: Path) -> None:
    from genai_skopje.answering.config import load_answering_settings

    assert load_answering_settings().sql_execute_max_vm_steps == 100000000
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    s1 = _src(data_dir, "items.csv", b"name,v\nA,1\nB,2\n", "S_F3_VM")
    with SqlStore(data_dir, readers, tools, None) as store:
        mat = store.materialize(s1)
        # Even with wall-clock timeout_ms=-1, deterministic VM-step budget succeeds!
        with SqlSession([("S1", mat)], timeout_ms=-1, progress_steps=1, execute_max_vm_steps=500000) as sess_ok:
            res_ok = sess_ok.execute("SELECT SUM(v) FROM items")
            assert res_ok.ok and res_ok.rows == ((3,),)
        # Tiny deterministic VM-step budget aborts cleanly with error_code='timeout' regardless of timeout_ms!
        with SqlSession([("S1", mat)], timeout_ms=60000, progress_steps=1, execute_max_vm_steps=1) as sess_cut:
            res_cut = sess_cut.execute("SELECT SUM(v) FROM items")
            assert not res_cut.ok and res_cut.error_code == "timeout"


def test_r008_fix2_file_order_rewrite_handles_comments_quotes_windows_and_comma_joins(tmp_path: Path) -> None:
    from genai_skopje.sql.engine import _ensure_file_order

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    s1 = _src(data_dir, "stops.csv", b"stop_code,name\nZ1,First\nA1,Second\n", "S_F2_ED")
    s2 = _src(data_dir, "other.csv", b"k,v\n1,2\n", "S_F2_ED2")
    with SqlStore(data_dir, readers, tools, None) as store:
        with SqlSession([("S1", store.materialize(s1)), ("S2", store.materialize(s2))]) as sess:
            bt = {t.sql_name.lower(): t for t in sess.tables}
            # Comments, brackets, escaped quotes, and parens before LIMIT are respected cleanly
            q = "SELECT [stop_code] -- limit\n /* limit */ FROM stops s WHERE s.name != 'limit''s' AND (1=1) LIMIT 1"
            rewritten = _ensure_file_order(q, bt)
            assert 'ORDER BY "s"._row LIMIT 1' in rewritten
            res = sess.execute(q)
            assert res.ok and res.rows == (("Z1",),)
            # Window function OVER (...), subquery FROM (...), and comma-join are left untouched
            q_win = "SELECT stop_code, ROW_NUMBER() OVER (ORDER BY stop_code) FROM stops"
            assert _ensure_file_order(q_win, bt) == q_win
            q_sub = "SELECT * FROM (SELECT stop_code FROM stops) LIMIT 1"
            assert _ensure_file_order(q_sub, bt) == q_sub
            q_cj = "SELECT s.stop_code FROM stops s, other o LIMIT 1"
            assert _ensure_file_order(q_cj, bt) == q_cj
            q_kw = "SELECT * FROM where LIMIT 1"
            assert _ensure_file_order(q_kw, bt) == q_kw


def test_r008b_fix2_rejects_duplicate_con_id_vs_concerts_id(tmp_path: Path) -> None:
    """Point 2: Dense 1..N join without exact-token affinity must be rejected even with duplicate keys."""
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    a_csv = "\n".join(["con_id,item", *(f"{i},A{i}_{k}" for i in range(1, 15) for k in (1, 2))]) + "\n"
    b_csv = "\n".join(["id,band", *(f"{i},Band{i}" for i in range(1, 15))]) + "\n"
    sa = _src(data_dir, "orders.csv", a_csv.encode("utf-8"), "S_B2_CON1")
    sb = _src(data_dir, "concerts.csv", b_csv.encode("utf-8"), "S_B2_CON2")
    with SqlStore(data_dir, readers, tools, None) as store:
        with SqlSession([("S1", store.materialize(sa)), ("S2", store.materialize(sb))], join_min_shared=6) as sess:
            _, fk_txt = sess.link_values_by_table(sess.tables, "Compare orders and concerts")
            assert "orders.con_id <-> concerts.id" not in fk_txt


def test_r008b_fix2_rejects_duplicate_cat_id_vs_cattle_id(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    a_csv = "\n".join(["cat_id,item", *(f"{i},C{i}_{k}" for i in range(1, 15) for k in (1, 2))]) + "\n"
    b_csv = "\n".join(["id,breed", *(f"{i},Cow{i}" for i in range(1, 15))]) + "\n"
    sa = _src(data_dir, "orders.csv", a_csv.encode("utf-8"), "S_B2_CAT1")
    sb = _src(data_dir, "cattle.csv", b_csv.encode("utf-8"), "S_B2_CAT2")
    with SqlStore(data_dir, readers, tools, None) as store:
        with SqlSession([("S1", store.materialize(sa)), ("S2", store.materialize(sb))], join_min_shared=6) as sess:
            _, fk_txt = sess.link_values_by_table(sess.tables, "Compare orders and cattle")
            assert "orders.cat_id <-> cattle.id" not in fk_txt


def test_r008b_fix2_rejects_duplicate_sup_id_vs_payroll_super_id(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    a_csv = "\n".join(["sup_id,item", *(f"{i},S{i}_{k}" for i in range(1, 15) for k in (1, 2))]) + "\n"
    b_csv = "\n".join(["super_id,wage", *(f"{i},{1000 + i}" for i in range(1, 15))]) + "\n"
    sa = _src(data_dir, "orders.csv", a_csv.encode("utf-8"), "S_B2_SUP1")
    sb = _src(data_dir, "payroll.csv", b_csv.encode("utf-8"), "S_B2_SUP2")
    with SqlStore(data_dir, readers, tools, None) as store:
        with SqlSession([("S1", store.materialize(sa)), ("S2", store.materialize(sb))], join_min_shared=6) as sess:
            _, fk_txt = sess.link_values_by_table(sess.tables, "Compare orders and payroll")
            assert "orders.sup_id <-> payroll.super_id" not in fk_txt


def test_r008b_fix2_rejects_duplicate_park_id_vs_parking_id(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    a_csv = "\n".join(["park_id,visit", *(f"{i},V{i}_{k}" for i in range(1, 15) for k in (1, 2))]) + "\n"
    b_csv = "\n".join(["id,lot", *(f"{i},Lot{i}" for i in range(1, 15))]) + "\n"
    sa = _src(data_dir, "visits.csv", a_csv.encode("utf-8"), "S_B2_PRK1")
    sb = _src(data_dir, "parking.csv", b_csv.encode("utf-8"), "S_B2_PRK2")
    with SqlStore(data_dir, readers, tools, None) as store:
        with SqlSession([("S1", store.materialize(sa)), ("S2", store.materialize(sb))], join_min_shared=6) as sess:
            _, fk_txt = sess.link_values_by_table(sess.tables, "Compare visits and parking")
            assert "visits.park_id <-> parking.id" not in fk_txt


def test_r008b_fix2_preserves_valid_fk_joins_with_duplicates(tmp_path: Path) -> None:
    """Point 2: Valid FK joins (districts.id<->district_stats.district_id, stop_id, route_id) remain preserved."""
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    d_csv = "\n".join(["id,name", *(f"{i},Dist{i}" for i in range(1, 15))]) + "\n"
    ds_csv = "\n".join(["district_id,val", *(f"{i},{i * 10 + k}" for i in range(1, 15) for k in (1, 2))]) + "\n"
    st_csv = "\n".join(["stop_id,stop_name", *(f"{i},Stop{i}" for i in range(1, 15))]) + "\n"
    stm_csv = "\n".join(["stop_id,seq", *(f"{i},{k}" for i in range(1, 15) for k in (1, 2))]) + "\n"
    r_csv = "\n".join(["route_id,code", *(f"{i},R{i}" for i in range(1, 15))]) + "\n"
    tr_csv = "\n".join(["route_id,trip", *(f"{i},T{i}_{k}" for i in range(1, 15) for k in (1, 2))]) + "\n"
    with SqlStore(data_dir, readers, tools, None) as store:
        s_d = _src(data_dir, "districts.csv", d_csv.encode("utf-8"), "SD1")
        s_ds = _src(data_dir, "district_stats.csv", ds_csv.encode("utf-8"), "SD2")
        with SqlSession([("S1", store.materialize(s_d)), ("S2", store.materialize(s_ds))], join_min_shared=6) as sess:
            _, fk1 = sess.link_values_by_table(sess.tables, "district stats")
            assert "districts.id <-> district_stats.district_id" in fk1
        s_st = _src(data_dir, "stops.csv", st_csv.encode("utf-8"), "SS1")
        s_stm = _src(data_dir, "stop_times.csv", stm_csv.encode("utf-8"), "SS2")
        with SqlSession([("S1", store.materialize(s_st)), ("S2", store.materialize(s_stm))], join_min_shared=6) as sess:
            _, fk2 = sess.link_values_by_table(sess.tables, "stop times")
            assert "stops.stop_id <-> stop_times.stop_id" in fk2
        s_r = _src(data_dir, "routes.csv", r_csv.encode("utf-8"), "SR1")
        s_tr = _src(data_dir, "trips.csv", tr_csv.encode("utf-8"), "SR2")
        with SqlSession([("S1", store.materialize(s_r)), ("S2", store.materialize(s_tr))], join_min_shared=6) as sess:
            _, fk3 = sess.link_values_by_table(sess.tables, "route trips")
            assert "routes.route_id <-> trips.route_id" in fk3 or "trips.route_id <-> routes.route_id" in fk3


def test_r008b_fix3_line_comment_before_limit_preserves_limit_and_file_order(tmp_path: Path) -> None:
    """Point 3: `--` line comment before LIMIT must never swallow ORDER BY ... LIMIT into the comment."""
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    rows = ["stop_code,stop_name", "Z999,First", *(f"S{i:03d},Mid{i}" for i in range(1, 20)), "A001,Last"]
    s_st = _src(data_dir, "stops.csv", ("\n".join(rows) + "\n").encode("utf-8"), "S_B3_LC")
    with SqlStore(data_dir, readers, tools, None, index_min_rows=5) as store:
        with SqlSession([("S1", store.materialize(s_st))]) as sess:
            res = sess.execute("SELECT stop_code FROM stops -- c\nLIMIT 1")
            assert res.ok and res.rows == (("Z999",),)


def test_r008b_fix3_trailing_line_comment_without_limit_preserves_file_order(tmp_path: Path) -> None:
    """Point 3: Trailing `--` line comment without LIMIT must not swallow injected ORDER BY _row."""
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    rows = ["stop_code,stop_name", "Z999,First", "S500,Second", "B002,Third", "A001,Fourth", "M100,Fifth", "C300,Sixth"]
    s_st = _src(data_dir, "stops.csv", ("\n".join(rows) + "\n").encode("utf-8"), "S_B3_TR")
    with SqlStore(data_dir, readers, tools, None, index_min_rows=5) as store:
        with SqlSession([("S1", store.materialize(s_st))]) as sess:
            res = sess.execute("SELECT stop_code FROM stops WHERE stop_code > '' -- trailing comment")
            assert res.ok and [r[0] for r in res.rows] == ["Z999", "S500", "B002", "A001", "M100", "C300"]


def test_r008b_fix3_block_comment_before_limit_preserves_limit_and_file_order(tmp_path: Path) -> None:
    """Point 3: Block comment `/* */` before LIMIT and string literals containing `--` remain intact."""
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    rows = ["stop_code,stop_name", "Z999,First", "S500,Second", "A001,Third", "B002,Fourth", "C003,Fifth", "D004,Sixth"]
    s_st = _src(data_dir, "stops.csv", ("\n".join(rows) + "\n").encode("utf-8"), "S_B3_BC")
    with SqlStore(data_dir, readers, tools, None, index_min_rows=5) as store:
        with SqlSession([("S1", store.materialize(s_st))]) as sess:
            res = sess.execute("SELECT '--keep' AS tag, stop_code FROM stops /* c */ LIMIT 1")
            assert res.ok and res.rows == (("--keep", "Z999"),)
