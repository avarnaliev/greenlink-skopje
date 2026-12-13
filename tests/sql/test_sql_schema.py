"""Tests for budget-aware multi-source schema rendering (Round 001, CTDD).

Verifies:
- ALL sources (SQL tables AND non-tabular documents AND guides AND unreadable sources) are listed;
- Columns, SQL types, titles/units, and sample rows are shown clearly;
- When many tables exceed `schema_max_tokens`, progressive trimming falls back cleanly to compact summaries +
  `_manifest` guidance without dropping any source or exceeding the token budget!
"""

from pathlib import Path

from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Source
from genai_skopje.packing import SourceAlias, load_packing_settings
from genai_skopje.sql.engine import SqlSession
from genai_skopje.sql.schema import format_sql_result, render_schema, render_sources
from genai_skopje.sql.store import SqlStore
from genai_skopje.tools.config import load_tool_settings


def _sha256(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _src(data_dir: Path, name: str, raw: bytes, sid: str) -> Source:
    rel = f"sources/{name.lstrip('/')}"
    full = data_dir / rel
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(raw)
    return Source(sid, rel, "test", Path(name).name, "pub", "CC0", len(raw), _sha256(full))


def test_render_sources_lists_sql_documents_guides_and_unreadable(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    s_csv = _src(data_dir, "trees.csv", b"species,count\nOak,12\n", "S1_ID")
    s_md = _src(data_dir, "policy.md", b"# Policy\nNo cutting.\n", "S2_ID")
    readers, tools = load_reader_settings(), load_tool_settings()

    with SqlStore(data_dir, readers, tools, tmp_path / "cache") as store:
        mat_csv = store.materialize(s_csv)
        mat_md = store.materialize(s_md)
        aliases = (
            SourceAlias("S1", "S1_ID", "trees.csv", "table", None, ()),
            SourceAlias("S2", "S2_ID", "policy.md", "markdown", None, ()),
            SourceAlias("G1", "G1_ID", "guide.md", "markdown", None, ()),
            SourceAlias("S3", "S3_ID", "broken.jpg", None, "unsupported", ()),
        )
        with SqlSession([("S1", mat_csv)]) as session:
            text = render_sources(aliases, {"S1_ID": mat_csv, "S2_ID": mat_md}, session, guide_ids={"G1_ID"})

    assert "S1: trees.csv" in text and "SQL table" in text
    assert "S2: policy.md" in text and "Document" in text and "use_documents" in text
    assert "G1: guide.md" in text and "Guide" in text
    assert "S3: broken.jpg" in text and "Unreadable" in text


def test_render_schema_shows_columns_types_samples_and_fits_tight_budget(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()
    sources = [
        _src(data_dir, f"tbl_{i:02d}.csv", f"region,year_2024,value\nNorth,2024,{i * 10}\nSouth,2024,{i * 20}\n".encode(),
             f"SRC{i:02d}")
        for i in range(1, 15)
    ]

    with SqlStore(data_dir, readers, tools, tmp_path / "cache") as store:
        mat = [(f"S{i}", store.materialize(s)) for i, s in enumerate(sources, start=1)]
        with SqlSession(mat) as session:
            # Generous budget with cap >= table count: every table gets columns + sample rows.
            full = render_schema(
                session, "What is the value for tbl_01?", packing,
                max_tokens=6000, sample_rows=2, schema_max_full_tables=14,
            )
            assert full.cut == 0
            assert "tbl_01" in full.text and "North" in full.text and "INTEGER" in full.text

            # Tight budget: triggers progressive compact mode + _manifest hint while keeping within budget.
            tight = render_schema(session, "What is the value for tbl_07?", packing, max_tokens=300, sample_rows=3)
            assert tight.cut > 0
            assert "_manifest" in tight.text
            assert "tbl_07" in tight.text


def test_format_sql_result_formats_table_truncation_and_errors(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    s1 = _src(data_dir, "t.csv", b"a,b\n1,hello\n2,world\n3,more\n", "S1")
    with SqlStore(data_dir, load_reader_settings(), load_tool_settings(), tmp_path / "cache") as store:
        with SqlSession([("S1", store.materialize(s1))], max_rows=2) as session:
            res = session.execute("SELECT a, b FROM t ORDER BY a")
            txt = format_sql_result(res)
            assert "a | b" in txt and "1 | hello" in txt and "truncated" in txt.lower()

            empty = session.execute("SELECT a, b FROM t WHERE a = 999")
            assert "0 rows" in format_sql_result(empty)

            err = session.execute("SELECT missing FROM t")
            err_txt = format_sql_result(err)
            assert "ERROR" in err_txt and "missing" in err_txt

            null_res = session.execute("SELECT NULL AS missing_val")
            assert "NULL" in format_sql_result(null_res)


def test_render_schema_empty_session_and_unit_and_compact_tables(tmp_path: Path) -> None:
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    packing = load_packing_settings()
    with SqlSession([]) as empty_session:
        empty = render_schema(empty_session, "Q?", packing, max_tokens=500, sample_rows=2)
        assert empty.text == "(none)" and empty.cut == 0

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    # Create 10 tables with titles & units to trigger BOTH chosen_full AND compact_rest in Tier 2!
    srcs = [
        _src(data_dir, f"series_{i:02d}.csv", f"area,val\nZone_{i},{i * 100}\n".encode("utf-8"), f"SR{i:02d}")
        for i in range(1, 11)
    ]
    with SqlStore(data_dir, readers, tools, tmp_path / "cache") as store:
        mats = []
        for i, s in enumerate(srcs, start=1):
            m = store.materialize(s)
            t = m.tables[0]
            enriched = TableMeta(
                t.name, t.original_name, t.locator_kind, t.row_count,
                tuple(ColumnMeta(c.name, c.sql_type, c.original, "GWh" if c.name == "val" else "") for c in t.columns),
                title=f"Energy Series {i}", unit="GWh",
            )
            mats.append((f"S{i}", SourceSql(m.source_id, m.original_file, m.reader, m.db_path, (enriched,))))
        with SqlSession(mats) as session:
            # Medium budget fits 1-2 full tables + several compact lines under "Other tables:"
            mid = render_schema(session, "series_01 energy", packing, max_tokens=360, sample_rows=2)
            assert "Unit: GWh" in mid.text and "Other tables:" in mid.text and "_manifest" in mid.text
            assert "Values of area:" in mid.text
            # Ultra-tiny budget skips chosen_full cleanly (header only / compact only)
            tiny = render_schema(session, "series_01", packing, max_tokens=60, sample_rows=2)
            assert "_manifest" in tiny.text

    # High-cardinality TEXT column (> max_values) returns None; >4 low-cardinality TEXT cols stop at cap.
    s_wide = _src(
        data_dir, "cats.csv",
        ("c1,c2,c3,c4,c5,high\n" + "\n".join(f"a,b,c,d,e,v{i}" for i in range(25)) + "\n").encode("utf-8"),
        "SR_CAT",
    )
    with SqlStore(data_dir, readers, tools, tmp_path / "cache") as store:
        with SqlSession([("S1", store.materialize(s_wide))]) as session:
            assert session.distinct_values("cats", "high", max_values=10) is None
            assert session.distinct_values("cats", "c1", max_values=10) == ("a",)
            rendered = render_schema(session, "cats", packing, max_tokens=2000, sample_rows=1)
            assert "Values of c1: a" in rendered.text and "Values of c5:" not in rendered.text


def test_r002_idf_table_ranking_wide_sample_compaction_and_mixed_zip_source_line(tmp_path: Path) -> None:
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()

    # 1. IDF ranking: rare query term ("fares") beats stopword-heavy long titles on other tables!
    srcs = [
        _src(data_dir, f"t{i:02d}.csv", f"year,val\n2024,{i}\n".encode("utf-8"), f"S{i:02d}")
        for i in range(1, 11)
    ]
    with SqlStore(data_dir, readers, tools, tmp_path / "cache") as store:
        mats = []
        for i, s in enumerate(srcs, start=1):
            m = store.materialize(s)
            t = m.tables[0]
            title = (
                "Local bus fares index by region" if i == 7
                else f"Passenger journeys on local bus services by region and country and status of area part {i}"
            )
            enriched = TableMeta(t.name, t.original_name, t.locator_kind, 100 if i != 7 else 20, t.columns, title=title)
            mats.append((f"S{i}", SourceSql(m.source_id, m.original_file, m.reader, m.db_path, (enriched,))))
        with SqlSession(mats) as session:
            rs = render_schema(session, "How did local bus fares change by region?", packing, max_tokens=300, sample_rows=1)
            assert "Table t07 " in rs.text

        # Concise exact-topic title beats verbose title on equal matched terms!
        mats_tie = []
        for i, s in enumerate(srcs, start=1):
            m = store.materialize(s)
            t = m.tables[0]
            if i == 1:
                title = "Passenger journeys on local bus services by region"
            elif i == 2:
                title = "Concessionary passenger journeys as a percentage on local bus services by region and status"
            else:
                title = f"Other transport statistics table {i}"
            enriched = TableMeta(t.name, t.original_name, t.locator_kind, 40, t.columns, title=title)
            mats_tie.append((f"S{i}", SourceSql(m.source_id, m.original_file, m.reader, m.db_path, (enriched,))))
        with SqlSession(mats_tie) as session:
            rs2 = render_schema(
                session, "How did passenger journeys on local bus services change by region?",
                packing, max_tokens=320, sample_rows=1,
            )
            assert "Table t01 " in rs2.text and "Table t02 " not in rs2.text

    # 2. Wide table (> 16 cols) compacts Sample rows with "+N more cols" while preserving Values of!
    cols = ["group_name", *(f"y_{y}" for y in range(2000, 2025))]
    row1 = ["Alpha", *(str(i) for i in range(25))]
    s_wide = _src(data_dir, "wide25.csv", (",".join(cols) + "\n" + ",".join(row1) + "\n").encode("utf-8"), "S_W25")
    with SqlStore(data_dir, readers, tools, tmp_path / "cache") as store:
        mat_w = store.materialize(s_wide)
        with SqlSession([("S1", mat_w)]) as session:
            rendered = render_schema(session, "Alpha", packing, max_tokens=2000, sample_rows=1)
            assert "Values of group_name: Alpha" in rendered.text
            assert "more cols)" in rendered.text

    # 3. Mixed ZIP (has_documents=True) notes non-tabular documents right on the source line!
    mat_mixed = SourceSql(mat_w.source_id, "bundle.zip", "zip", mat_w.db_path, mat_w.tables, has_documents=True)
    alias = SourceAlias("S1", mat_w.source_id, "bundle.zip", "zip", None, ())
    with SqlSession([("S1", mat_mixed)]) as session:
        src_text = render_sources((alias,), {mat_w.source_id: mat_mixed}, session, guide_ids=set())
        assert "use_documents" in src_text and "SQL table(s):" in src_text


def test_finding2_10_and_wide_column_selection_in_schema(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()

    # Finding #2: Cyrillic & accented column originals appear alongside SQL identifiers in schema!
    s_mk = _src(data_dir, "mk.csv", "Општина,Население,Année\nЦентар,45000,2024\n".encode("utf-8"), "S_MK")
    # Wide 35-column table: deterministic column pruning keeps key cols + question-matching year cols + tail!
    wide_hdr = ["district", *(f"y_{y}" for y in range(1995, 2029))]
    wide_row = ["North", *(str(i) for i in range(34))]
    s_w35 = _src(data_dir, "w35.csv", (",".join(wide_hdr) + "\n" + ",".join(wide_row) + "\n").encode("utf-8"), "S_W35")

    with SqlStore(data_dir, readers, tools, tmp_path / "cache") as store:
        m_mk = store.materialize(s_mk)
        m_w35 = store.materialize(s_w35)
        with SqlSession([("S1", m_mk)]) as sess_mk:
            rs_mk = render_schema(sess_mk, "Население по општина", packing, max_tokens=2000, sample_rows=1)
            assert 'col_1 "Општина"' in rs_mk.text
            assert 'col_2 "Население"' in rs_mk.text
            assert 'annee "Année"' in rs_mk.text
        with SqlSession([("S1", m_w35)]) as sess_w:
            # Generous budget shows ALL 35 columns; tight budget prunes to question-matched + key + tail cols!
            rs_full = render_schema(sess_w, "Compare y_2007 and y_2028 in North", packing, max_tokens=2000, sample_rows=1)
            assert "y_1998" in rs_full.text and "other cols; query _manifest" not in rs_full.text
            rs_w = render_schema(sess_w, "Compare y_2007 and y_2028 in North", packing, max_tokens=160, sample_rows=1)
            assert "y_2007" in rs_w.text and "y_2028" in rs_w.text and "other cols; query _manifest" in rs_w.text

        # Tier-2 wide-column pruning + long-text distinct-value skip (both branches of lines 148 & 257).
        long_note = "a very long descriptive note exceeding thirty six characters"
        w40_hdr = ["district", "long_desc", *(f"y_{y}" for y in range(1985, 2023))]
        w40_row = ["South", long_note, *(str(i) for i in range(38))]
        w40_csv = (",".join(w40_hdr) + "\n" + ",".join(w40_row) + "\n").encode("utf-8")
        mats_6w = [
            (f"S{i}", store.materialize(_src(data_dir, f"w40_{i}.csv", w40_csv, f"S_W40_{i}")))
            for i in range(1, 7)
        ]
        with SqlSession(mats_6w) as sess_6w:
            rs_full6 = render_schema(sess_6w, "Compare y_2001 in South", packing, max_tokens=4000, sample_rows=1)
            assert "Values of long_desc:" not in rs_full6.text
            rs_tier2 = render_schema(sess_6w, "Compare y_2001 in w40_1", packing, max_tokens=560, sample_rows=1)
            assert "y_2001" in rs_tier2.text and "other cols; query _manifest" in rs_tier2.text and rs_tier2.cut >= 1

        # Finding #10: failed_ids render as Unreadable (sql_materialize_error), NEVER Document / use_documents!
        a_fail = SourceAlias("S2", "S_FAIL", "corrupt.csv", "table", None, ())
        with SqlSession([("S1", m_mk)]) as sess_mk:
            src_txt = render_sources((a_fail,), {}, sess_mk, guide_ids=set(), failed_ids={"S_FAIL"})
            assert "Unreadable" in src_txt and "use_documents" not in src_txt

        # Round 003: `shown` counter + plural/categorical L2 Cosine ranking + 0-row stored value hint!
        assert rs_full6.shown == 6 and rs_tier2.shown == 1
        s_fl = _src(data_dir, "flt.csv", b"item,val\nAlpha,12.5\nBeta,20.0\n", "S_FLT")
        with SqlSession([("S1", store.materialize(s_fl))]) as sess_fl:
            rs_fl = render_schema(sess_fl, "item", packing, max_tokens=1000, sample_rows=1)
            assert rs_fl.shown == 1
            empty_res = sess_fl.execute("SELECT val FROM flt WHERE item = 'alpha'")
            assert "'Alpha'" in format_sql_result(empty_res)


def test_r004_crosslingual_zero_overlap_tiebreak_prefix_stem_and_schema_links(tmp_path: Path) -> None:
    from genai_skopje.sql.schema import _rank_tables
    from genai_skopje.sql.store import SourceSql, TableMeta

    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()
    s_notes = _src(data_dir, "notes.csv", b"code,text\nN1,Note explanation\n", "SN")
    s_mk = _src(data_dir, "zelenilo.csv", "Општина,Површина\nЦентар,1200\nКарпош,850\n".encode("utf-8"), "SMK")
    s_fi = _src(data_dir, "energia.csv", "Alue,Energiankulutus\nEspoo,4500\n".encode("utf-8"), "SFI")

    with SqlStore(data_dir, readers, tools, tmp_path / "cache") as store:
        mn = store.materialize(s_notes)
        mmk = store.materialize(s_mk)
        mfi = store.materialize(s_fi)
        t_notes = mn.tables[0]
        mn_aux = SourceSql(mn.source_id, mn.original_file, mn.reader, mn.db_path, (
            TableMeta(t_notes.name, "Notes", t_notes.locator_kind, 50, t_notes.columns, title="Notes"),
        ))
        t_mk = mmk.tables[0]
        mmk_titled = SourceSql(mmk.source_id, mmk.original_file, mmk.reader, mmk.db_path, (
            TableMeta(t_mk.name, "Зелен катастар", t_mk.locator_kind, 20, t_mk.columns,
                      title="Табела за јавно зеленило по општини во градот"),
        ))
        with SqlSession([("S1", mn_aux), ("S2", mmk_titled), ("S3", mfi)]) as sess:
            # 1. Zero-overlap English question over Cyrillic/Finnish tables MUST rank numeric data tables ABOVE Notes!
            ranked0 = _rank_tables(sess.tables, "How many hectares of parks exist by municipality?", sess)
            assert ranked0[-1].sql_name == "notes"
            # 2. Accent-folded stem matches "bâtiments" with "energia" if titled "Bâtiment" and cell value 'Espoo' in vals!
            ranked_val = _rank_tables(sess.tables, "What was the value in Espoo?", sess)
            assert ranked_val[0].sql_name == "energia"
            # 3. Cyrillic inflection "општини" (општи) matches "Општина" (општи)!
            ranked_mk = _rank_tables(sess.tables, "Колкава е површината по општини?", sess)
            assert ranked_mk[0].sql_name == "zelenilo"
            # 4. Schema renders candidate filter values inline inside the table block before Turn 1!
            rs = render_schema(sess, "What was energy use in Espoo?", packing, max_tokens=2000, sample_rows=1)
            assert "Candidate filter values:" in rs.text and "'Espoo'" in rs.text


def test_r005_comma_digits_single_link_call_compact_cols_manifest_width_and_mk_gje(
    tmp_path: Path, monkeypatch,
) -> None:
    from genai_skopje.sql.schema import _ir_tokens

    # 1. Macedonian Ѓ/Ќ stay distinct from Г/К in _ir_tokens!
    assert _ir_tokens("Ѓорче") != _ir_tokens("Горче")
    assert _ir_tokens("Ќерамидница") != _ir_tokens("Керамидница")

    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()
    s_amb = _src(data_dir, "amb.csv", b'label,val\nA,"1,250"\nB,"2,300"\n', "S_AMB")
    big_rows = ["cat,num", *(f"{'Alpha' if i % 2 == 0 else 'Beta'},{i}" for i in range(650))]
    s_big = _src(data_dir, "big650.csv", ("\n".join(big_rows) + "\n").encode("utf-8"), "S_BIG")
    extra = [
        _src(data_dir, f"ex_{i:02d}.csv", f"k{i},v{i}\nx,1\n".encode("utf-8"), f"SX_{i:02d}")
        for i in range(1, 10)
    ]

    with SqlStore(data_dir, readers, tools, tmp_path / "cache") as store:
        m_amb = store.materialize(s_amb)
        m_big = store.materialize(s_big)
        m_ex = [(f"E{i}", store.materialize(s)) for i, s in enumerate(extra, start=1)]

        # 2. comma_digits annotation + Values of on >500-row table via distinct_sample_rows
        with SqlSession([("S1", m_amb), ("S2", m_big), *m_ex]) as sess:
            link_calls = [0]
            orig_link = sess.link_values_by_table

            def _counted_link(*a, **kw):
                link_calls[0] += 1
                return orig_link(*a, **kw)

            monkeypatch.setattr(sess, "link_values_by_table", _counted_link)
            rs_full = render_schema(sess, "amb val big650", packing, max_tokens=6000, sample_rows=1)
            assert "REPLACE(val, ',', '')" in rs_full.text and "REPLACE(val, ',', '.')" in rs_full.text
            assert "Values of cat: Alpha, Beta" in rs_full.text
            assert link_calls[0] == 1

            # 3. Tier-2 calls link_values_by_table ONCE and shows column previews in `Other tables:`!
            link_calls[0] = 0
            rs_tier2 = render_schema(sess, "amb val", packing, max_tokens=320, sample_rows=1)
            assert link_calls[0] == 1
            assert "Other tables:" in rs_tier2.text and "[k" in rs_tier2.text

            # 4. _manifest `columns` cell is NOT truncated at 160 chars!
            wide_cols = ", ".join(f"col_long_name_{i} (INTEGER)" for i in range(25))
            from genai_skopje.sql.engine import SqlResult
            m_res = SqlResult(True, columns=("table_name", "columns"), rows=(("wide", wide_cols),))
            fmt_m = format_sql_result(m_res)
            assert "col_long_name_24" in fmt_m


def test_r006_schema_es_stem_accent_tokens_helper_views_and_rank_edges(tmp_path: Path) -> None:
    import io
    import zipfile
    from genai_skopje.sql.schema import _format_table_compact, _ir_tokens, _rank_tables

    # 1. -es stem ("buses" -> "bus") + non-ASCII Latin folding ("années" -> "annee")
    toks = _ir_tokens("Local buses and Bâtiments Années")
    assert "bus" in toks and "batiment" in toks and "annee" in toks

    # 2. GTFS helper views + FK extra_notes across roomy, pruned, and Tier-2 tight budgets + _rank_tables edges
    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("trips.txt", "route_id,service_id,trip_id\n" + "\n".join(f"R1,S1,T{i}" for i in range(8)) + "\n")
        zf.writestr(
            "stop_times.txt",
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            + "\n".join(f"T{i},08:0{i}:00,08:0{i}:00,ST1,1" for i in range(8)) + "\n",
        )
    s_gtfs = _src(data_dir, "gtfs.zip", zbuf.getvalue(), "SG")
    s_cats = _src(data_dir, "cats5.csv", b"c1,c2,c3,c4,c5,n\nalpha,beta,c,d,e,1\n", "SC5")
    extras = [_src(data_dir, f"t_{i}.csv", b"k,v\nx,1\n", f"SE{i}") for i in range(6)]
    with SqlStore(data_dir, readers, tools, None) as store:
        mg = store.materialize(s_gtfs)
        mc = store.materialize(s_cats)
        me = [(f"E{i}", store.materialize(s)) for i, s in enumerate(extras, start=1)]
        with SqlSession([("S1", mg), ("S2", mc), *me], join_min_shared=5) as sess:
            assert "[" not in _format_table_compact(sess.tables[0], max_cols=0)
            ranked_no_sess = _rank_tables(sess.tables, "stop_times", session=None)
            assert len(ranked_no_sess) == len(sess.tables) and ranked_no_sess[0].sql_name == "stop_times"
            ranked_sess = _rank_tables(sess.tables, "alpha beta", session=sess)
            assert len(ranked_sess) == len(sess.tables) and ranked_sess[0].sql_name == "cats5"

            rs_roomy = render_schema(sess, "trip_id", packing, max_tokens=5000, sample_rows=1)
            assert "Helper views:" in rs_roomy.text and "gtfs_trip_stops" in rs_roomy.text

            rs_pruned = render_schema(
                sess, "trip_id", packing, max_tokens=380, sample_rows=1, schema_max_full_tables=9,
            )
            assert rs_pruned.cut == 0

            rs_mid = render_schema(sess, "trip_id", packing, max_tokens=280, sample_rows=1)
            assert "Helper views:" in rs_mid.text and rs_mid.cut >= 1

            rs_tiny = render_schema(sess, "trip_id", packing, max_tokens=55, sample_rows=1)
            assert "_manifest" in rs_tiny.text and "Helper views:" not in rs_tiny.text


def test_r006_many_tables_preserve_all_table_names_in_other_tables(tmp_path: Path) -> None:
    from genai_skopje.sql.store import ColumnMeta, SourceSql, TableMeta

    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()
    csv12 = (",".join(f"col_measure_{j}" for j in range(1, 13)) + "\n" + ",".join("1" for _ in range(12)) + "\n").encode()
    s_base = _src(data_dir, "base.csv", csv12, "SB")
    with SqlStore(data_dir, readers, tools, None) as store:
        m = store.materialize(s_base)
        t = m.tables[0]
        mats = [
            (
                f"S{i}",
                SourceSql(
                    f"SID_{i}", f"sheet_{i:02d}.csv", "table", m.db_path,
                    (TableMeta(t.name, f"Sheet {i}", "row", 20, t.columns, title=f"Transport statistic {i}"),),
                ),
            )
            for i in range(1, 56)
        ]
        with SqlSession(mats, value_linking=False) as sess:
            rs = render_schema(sess, "What was transport statistic 42?", packing, max_tokens=1800, sample_rows=1)
            missing = [
                st.sql_name for st in sess.tables
                if f"Table {st.sql_name} " not in rs.text and f"- {st.sql_name} (" not in rs.text
            ]
            assert missing == []
            assert "[col_measure_1," in rs.text


def test_r008_schema_always_caps_full_tables_and_lists_rest_in_directory(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()
    srcs = [
        _src(data_dir, f"series_{i:02d}.csv", f"district,val_{i:02d}\nCenter,{i * 10}\n".encode("utf-8"), f"SCAP_{i:02d}")
        for i in range(1, 11)
    ]
    with SqlStore(data_dir, readers, tools, None) as store:
        mats = [(f"S{i}", store.materialize(s)) for i, s in enumerate(srcs, start=1)]
        with SqlSession(mats) as sess:
            rs = render_schema(
                sess, "What is val_07 in series_07?", packing,
                max_tokens=6000, sample_rows=1, schema_max_full_tables=4,
            )
            assert rs.shown == 4 and rs.cut == 6
            assert "Table series_07 " in rs.text
            assert "Other tables:" in rs.text
            for st in sess.tables:
                assert f"Table {st.sql_name} " in rs.text or f"- {st.sql_name} (" in rs.text


def test_r008_schema_shows_top_columns_full_and_remaining_columns_by_name_only(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()
    cols = ["district", *(f"metric_{i:02d}" for i in range(1, 16)), "solar_kw"]
    row = ["Centar", *(str(i) for i in range(1, 16)), "420"]
    s_wide = _src(data_dir, "energy.csv", (",".join(cols) + "\n" + ",".join(row) + "\n").encode("utf-8"), "SW18")
    with SqlStore(data_dir, readers, tools, None) as store:
        with SqlSession([("S1", store.materialize(s_wide))]) as sess:
            rs = render_schema(
                sess, "Total solar_kw in Centar", packing,
                max_tokens=3000, sample_rows=1, schema_max_full_cols=5,
            )
            assert "solar_kw (INTEGER)" in rs.text
            assert "Other columns:" in rs.text
            for col_name in cols:
                assert col_name in rs.text


def test_r008_schema_renders_tied_twins_together_with_difference_notes(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()
    s_23 = _src(data_dir, "emissions_2023.csv", b"sector,co2_t\nTransport,500\n", "STW23")
    s_24 = _src(data_dir, "emissions_2024.csv", b"sector,co2_t\nTransport,480\n", "STW24")
    s_dis = _src(data_dir, "parking.csv", b"zone,spaces\nA,100\n", "STW_DIS")
    with SqlStore(data_dir, readers, tools, None) as store:
        mats = [("S1", store.materialize(s_23)), ("S2", store.materialize(s_24)), ("S3", store.materialize(s_dis))]
        with SqlSession(mats) as sess:
            rs = render_schema(
                sess, "What is transport co2_t?", packing,
                max_tokens=3000, sample_rows=1, schema_max_full_tables=2,
            )
            assert "Table emissions_2023 " in rs.text and "Table emissions_2024 " in rs.text
            assert "Differs from twin" in rs.text


def test_r008_schema_ranks_cyrillic_question_against_latin_table_and_filename(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()
    s_k = _src(data_dir, "karpos_parks_2022.csv", b"park,area_m2\nParkA,1000\n", "SCYR_K")
    s_c = _src(data_dir, "centar_parks_2024.csv", b"park,area_m2\nParkB,2500\n", "SCYR_C")
    with SqlStore(data_dir, readers, tools, None) as store:
        mats = [("S1", store.materialize(s_k)), ("S2", store.materialize(s_c))]
        with SqlSession(mats) as sess:
            rs = render_schema(
                sess, "Вкупна површина на паркови во Центар 2024?", packing,
                max_tokens=3000, sample_rows=1, schema_max_full_tables=1,
            )
            assert "Table centar_parks_2024 " in rs.text
            assert "Table karpos_parks_2022 " not in rs.text
            assert "- karpos_parks_2022 (" in rs.text


def test_r008_schema_order_with_tied_twins_promotes_sibling_into_cap(tmp_path: Path) -> None:
    from genai_skopje.sql.schema import _order_with_tied_twins

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    srcs = [
        _src(data_dir, f"t{i}.csv", f"a,b\n{i},{i}\n".encode("utf-8"), f"ST{i}")
        for i in range(1, 5)
    ]
    with SqlStore(data_dir, readers, tools, None) as store:
        mats = [(f"S{i}", store.materialize(s)) for i, s in enumerate(srcs, start=1)]
        with SqlSession(mats) as sess:
            t1, t2, t3, t4 = sess.tables
            # Tied twins t1 & t3 with cap=2 -> t3 promoted ahead of non-twin t2
            promoted = _order_with_tied_twins([t1, t2, t3, t4], frozenset({"t1", "t3"}), cap=2)
            assert [t.sql_name for t in promoted[:2]] == ["t1", "t3"]
            # No twin in top -> order unchanged
            same = _order_with_tied_twins([t2, t4, t1, t3], frozenset({"t1", "t3"}), cap=2)
            assert [t.sql_name for t in same] == ["t2", "t4", "t1", "t3"]
            # All slots already twins -> 3rd twin stays in rest cleanly
            capped = _order_with_tied_twins([t1, t2, t3, t4], frozenset({"t1", "t2", "t3"}), cap=2)
            assert [t.sql_name for t in capped[:2]] == ["t1", "t2"] and capped[2].sql_name == "t3"


def test_r008_schema_two_source_diversity_prevents_large_source_crowding_second_source(tmp_path: Path) -> None:
    from genai_skopje.sql.schema import _order_with_tied_twins
    from genai_skopje.sql.store import SourceSql, TableMeta

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    s_big = _src(data_dir, "big.csv", b"region,val\nNorth,1\n", "S_BIG")
    s_two = _src(data_dir, "other.csv", b"region,val\nSouth,2\n", "S_TWO")
    with SqlStore(data_dir, readers, tools, None) as store:
        mb = store.materialize(s_big)
        mt = store.materialize(s_two)
        t0 = mb.tables[0]
        big_tables = tuple(
            TableMeta(t0.name, f"Sheet_{i}", "sheet_row", t0.row_count, t0.columns, sheet_name=f"Sheet_{i}")
            for i in range(1, 9)
        )
        mb_multi = SourceSql("S_BIG", "big.xlsx", "xlsx", mb.db_path, big_tables)
        with SqlSession([("S1", mb_multi), ("S2", mt)]) as sess:
            big_st = [st for st in sess.tables if st.source_id == "S_BIG"]
            two_st = [st for st in sess.tables if st.source_id == "S_TWO"][0]
            ranked = [*big_st, two_st]
            scores = {st.sql_name: (10.0 - i * 0.1) for i, st in enumerate(big_st)}
            scores[two_st.sql_name] = 5.0
            ordered = _order_with_tied_twins(ranked, frozenset(), cap=6, scores=scores, max_per_source=1)
            assert two_st in ordered[:6]


def test_r008b_fix1_wide_table_promotes_value_matched_column_to_full_with_samples(tmp_path: Path) -> None:
    """Point 1: A late column whose value matches the question must appear in Columns: with matched samples."""
    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()
    # 18 columns: 14 leading text/numeric cols, col #16 holds the status/category value named in the question.
    headers = ["id", *(f"attr_{i}" for i in range(1, 15)), "zone_flag", "misc_a", "misc_b"]
    rows = [
        ["1", *(f"v{i}" for i in range(1, 15)), "protected_canopy", "x1", "y1"],
        ["2", *(f"w{i}" for i in range(1, 15)), "urban_meadow", "x2", "y2"],
        ["3", *(f"z{i}" for i in range(1, 15)), "riparian_belt", "x3", "y3"],
    ]
    csv_bytes = ("\n".join([",".join(headers), *(",".join(r) for r in rows)]) + "\n").encode("utf-8")
    src = _src(data_dir, "parcels.csv", csv_bytes, "S_WIDE_VAL")
    with SqlStore(data_dir, readers, tools, None) as store:
        mat = store.materialize(src)
        with SqlSession([("S1", mat)]) as sess:
            rs = render_schema(
                sess, "How many parcels are in urban_meadow?", packing,
                max_tokens=3000, sample_rows=1, schema_max_full_cols=6, distinct_max_cols=2,
            )
            col_line = next(ln for ln in rs.text.splitlines() if ln.startswith("  Columns:"))
            other_lines = [ln for ln in rs.text.splitlines() if ln.startswith("  Other columns:")]
            assert "zone_flag (TEXT)" in col_line
            assert all("zone_flag" not in ln for ln in other_lines)
            val_lines = [ln for ln in rs.text.splitlines() if "Values of zone_flag" in ln]
            assert val_lines and "urban_meadow" in val_lines[0]


def test_r008b_fix1_cyrillic_question_promotes_latin_value_matched_column_with_samples(tmp_path: Path) -> None:
    """Point 1: Cyrillic question matching a Latin/accented value in a late column promotes it with samples."""
    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()
    headers = ["id", *(f"col_{i}" for i in range(1, 15)), "opstina_code", "amount"]
    rows = [
        ["1", *(f"a{i}" for i in range(1, 15)), "Karpoš", "10"],
        ["2", *(f"b{i}" for i in range(1, 15)), "Aerodrom", "25"],
        ["3", *(f"c{i}" for i in range(1, 15)), "Centar", "40"],
    ]
    csv_bytes = ("\n".join([",".join(headers), *(",".join(r) for r in rows)]) + "\n").encode("utf-8")
    src = _src(data_dir, "grants.csv", csv_bytes, "S_CYR_VAL")
    with SqlStore(data_dir, readers, tools, None) as store:
        mat = store.materialize(src)
        with SqlSession([("S1", mat)]) as sess:
            rs = render_schema(
                sess, "Колку е износот во Карпош?", packing,
                max_tokens=3000, sample_rows=1, schema_max_full_cols=6, distinct_max_cols=2,
            )
            col_line = next(ln for ln in rs.text.splitlines() if ln.startswith("  Columns:"))
            assert "opstina_code (TEXT)" in col_line
            val_lines = [ln for ln in rs.text.splitlines() if "Values of opstina_code" in ln]
            assert val_lines and "Karpoš" in val_lines[0]


def test_r008b_fix1_workbook_many_sheets_ranks_sheet_and_promotes_value_matched_col(tmp_path: Path) -> None:
    """Point 1: In a many-sheet workbook with identical column names, value matching ranks the sheet & promotes col."""
    from genai_skopje.sql.store import SourceSql, TableMeta

    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()
    headers = ["row_label", *(f"c{i}" for i in range(1, 14)), "indicator_group", "val_2024"]
    f_lines = [",".join(headers)]
    for i in range(1, 21):
        f_lines.append(",".join([f"Row {i}", *(f"x{j}" for j in range(1, 14)), f"standard_group_{i}", str(i * 10)]))
    t_lines = [",".join(headers)]
    for i in range(1, 20):
        t_lines.append(",".join([f"Row {i}", *(f"x{j}" for j in range(1, 14)), f"other_group_{i}", str(i)]))
    t_lines.append(",".join(["Row 20", *(f"x{j}" for j in range(1, 14)), "Geothermal district heating", "92"]))
    s_fill = _src(data_dir, "fill.csv", ("\n".join(f_lines) + "\n").encode("utf-8"), "S_FILL")
    s_hit = _src(data_dir, "hit.csv", ("\n".join(t_lines) + "\n").encode("utf-8"), "S_HIT")
    with SqlStore(data_dir, readers, tools, None) as store:
        mf = store.materialize(s_fill)
        mh = store.materialize(s_hit)
        tf, th = mf.tables[0], mh.tables[0]
        mats = [
            (f"S{i}", SourceSql(f"WB_{i}", "stats_book.xlsx", "xlsx", mf.db_path, (
                TableMeta(tf.name, f"Sheet_{i}", "sheet_row", tf.row_count, tf.columns, sheet_name=f"Sheet_{i}"),
            )))
            for i in range(1, 11)
        ]
        mats.append(("S11", SourceSql("WB_11", "stats_book.xlsx", "xlsx", mh.db_path, (
            TableMeta(th.name, "Sheet_11", "sheet_row", th.row_count, th.columns, sheet_name="Sheet_11"),
        ))))
        with SqlSession(mats) as sess:
            rs = render_schema(
                sess, "What is val_2024 for Geothermal district heating?", packing,
                max_tokens=3500, sample_rows=1, schema_max_full_tables=3, schema_max_full_cols=6, distinct_max_cols=2,
            )
            assert "Table hit " in rs.text or "Table S11_hit " in rs.text
            hit_section = rs.text.split("Table hit ")[1].split("\n\n")[0] if "Table hit " in rs.text else ""
            col_line = next((ln for ln in hit_section.splitlines() if ln.startswith("  Columns:")), "")
            val_lines = [ln for ln in hit_section.splitlines() if "Values of indicator_group" in ln]
            assert "indicator_group (TEXT)" in col_line
            assert val_lines and "Geothermal district heating" in val_lines[0]


def test_r008b_fix6_schema_renders_twin_note_in_full_and_directory_when_untied(tmp_path: Path) -> None:
    """Point 6: Non-tied twin keeps difference note both in full schema and in Other tables directory."""
    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()
    s22 = _src(data_dir, "trees_2022.csv", b"species,height_m,district\nOak,12,Centar\n", "ST22")
    s23 = _src(data_dir, "trees_2023.csv", b"species,height_m,district\nOak,14,Centar\n", "ST23")
    with SqlStore(data_dir, readers, tools, None) as store:
        mats = [("S1", store.materialize(s22)), ("S2", store.materialize(s23))]
        with SqlSession(mats) as sess:
            rs_both = render_schema(
                sess, "Average tree height in 2023?", packing,
                max_tokens=3000, sample_rows=1, schema_max_full_tables=6,
            )
            assert "Differs from twin trees_2022" in rs_both.text
            assert "Differs from twin trees_2023" in rs_both.text
            rs_one = render_schema(
                sess, "Average tree height in 2023?", packing,
                max_tokens=3000, sample_rows=1, schema_max_full_tables=1,
            )
            assert "Table trees_2023 " in rs_one.text
            assert "Differs from twin trees_2022" in rs_one.text
            dir_lines = [ln for ln in rs_one.text.splitlines() if ln.startswith("- trees_2022 ")]
            assert dir_lines and "Differs from twin trees_2023" in dir_lines[0]


def test_pkg_a_sources_to_list_by_name_are_never_all_the_tables(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()
    s1 = _src(data_dir, "stops.csv", b"stop,line\nA,1\n", "SA")
    s2 = _src(data_dir, "permits.csv", b"permit,zone\nP1,1\n", "SB")

    with SqlStore(data_dir, readers, tools, tmp_path / "cache") as store:
        mats = [("S1", store.materialize(s1)), ("S2", store.materialize(s2))]
        with SqlSession(mats) as session:
            plain = render_schema(session, "What does the notes file say?", packing, max_tokens=4000, sample_rows=1)
            every = render_schema(session, "What does the notes file say?", packing, max_tokens=4000, sample_rows=1,
                                  compact_source_ids=frozenset({"SA", "SB"}))
            one = render_schema(session, "What does the notes file say?", packing, max_tokens=4000, sample_rows=1,
                                compact_source_ids=frozenset({"SB"}))

    assert every == plain and "Other tables:" not in every.text
    assert "Table stops [" in one.text and "Table permits [" not in one.text and "- permits (1 rows)" in one.text
