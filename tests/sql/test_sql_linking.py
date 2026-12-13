"""Single-behavior unit tests for deterministic pre-SQL linking (Round 008, CTDD).

Covers:
1. Cyrillic <-> Latin transliteration, accent folding, CamelCase/digit splitting, and year/code preservation;
2. Stdlib fielded Okapi BM25 ranking over filename, title, sheet/table names, columns, distinct values, and years;
3. Companion document cross-references and retrieval-hit signals boosting matching tables/sheets;
4. Twin-source disambiguation (year/edition/unit/area preference + tied-twin co-inclusion with diff summary);
5. Per-table column ranking (top relevant + structural columns full, remaining columns by name only);
6. Companion non-guide document excerpt extraction within token/char limits.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Source
from genai_skopje.locators import Member, Row, SheetRow, TableRow
from genai_skopje.packing import SourceAlias, load_packing_settings
from genai_skopje.readers import Chunk, Piece
from genai_skopje.retrieval.config import load_retrieval_settings
from genai_skopje.retrieval.rank import Hit, ScoreParts
from genai_skopje.retrieval.store import IndexStore
from genai_skopje.sql.engine import SqlSession
from genai_skopje.sql.linking import (
    LinkingConfig,
    bm25_field_scores,
    extract_companion_excerpts,
    rank_and_link_tables,
    rank_table_columns,
    tokenize_linking,
)
from genai_skopje.sql.store import ColumnMeta, SourceSql, SqlStore, TableMeta
from genai_skopje.tools.config import load_tool_settings


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _src(data_dir: Path, name: str, raw: bytes, sid: str) -> Source:
    rel = f"sources/{name.lstrip('/')}"
    full = data_dir / rel
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(raw)
    return Source(sid, rel, "test", Path(name).name, "pub", "CC0", len(raw), _sha256(full))


def test_r008_tokenize_cyrillic_latin_accents_camelcase_and_years() -> None:
    # Cyrillic <-> Latin equivalence (Macedonian/Slavic script folding + symmetric stemming)
    assert tokenize_linking("Скопје Центар") == tokenize_linking("Skopje Centar")
    assert {"skopje", "centar"} <= set(tokenize_linking("Скопје Центар"))
    # Macedonian Ѓ/Ќ stay distinct from Г/К
    assert tokenize_linking("Ѓорче") != tokenize_linking("Горче")
    assert tokenize_linking("Ќерамидница") != tokenize_linking("Керамидница")
    # Accented Latin + English light stemming + CamelCase + years & codes preserved
    toks = set(tokenize_linking("Bâtiments Années ezytreevCurrentTpoTrees BUS04aii NO2 2024/25"))
    assert {"batiment", "annee", "ezytreev", "current", "tpo", "tree", "bus04aii", "bus", "04", "no2", "2024", "25"} <= toks


def test_r008_bm25_ranks_table_by_filename_title_columns_and_years(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    s1 = _src(data_dir, "trees_2022.csv", b"ref,height\nT1,10\n", "S1")
    s2 = _src(data_dir, "trees_2024.gpkg.csv", b"ref,height\nT2,12\n", "S2")
    with SqlStore(data_dir, readers, tools, None) as store:
        m1 = store.materialize(s1)
        m2 = store.materialize(s2)
        # Rename m2's SQL table to an opaque identifier so ONLY original_file ("trees_2024.gpkg") carries "trees"/"2024"/"gpkg"!
        t2 = m2.tables[0]
        m2_opaque = SourceSql(
            m2.source_id, "trees_2024.gpkg", "gpkg", m2.db_path,
            (TableMeta(t2.name, "opaque_layer", t2.locator_kind, t2.row_count, t2.columns, title=""),),
        )
        with SqlSession([("S1", m1), ("S2", m2_opaque)]) as sess:
            plan = rank_and_link_tables(sess.tables, "Check reference values in the 2024 gpkg trees file", sess)
            assert plan.ranked[0].original_file == "trees_2024.gpkg"


def test_r008_bm25_uses_companion_doc_cross_reference_for_table_ranking(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    sa = _src(data_dir, "tab_a.csv", b"k,v\nA,10\n", "SA")
    sb = _src(data_dir, "tab_b.csv", b"k,v\nB,20\n", "SB")
    with SqlStore(data_dir, readers, tools, None) as store:
        ma, mb = store.materialize(sa), store.materialize(sb)
        with SqlSession([("S1", ma), ("S2", mb)]) as sess:
            comp_texts = {
                "SG": (
                    "SourceGuide.txt",
                    (
                        "tab_a.csv lists parking permit counts by zone.",
                        "tab_b.csv holds operating revenue and subsidy shares by metropolitan status.",
                    ),
                )
            }
            plan = rank_and_link_tables(
                sess.tables, "What is the operating revenue share by metropolitan status?", sess,
                companion_texts=comp_texts,
            )
            assert plan.ranked[0].sql_name == "tab_b"


def test_r008_bm25_uses_retrieval_hit_signal_to_boost_matching_sheet(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    s1 = _src(data_dir, "bus01.csv", b"metric,val\nX,10\n", "S_B1")
    s2 = _src(data_dir, "bus03.csv", b"metric,val\nY,20\n", "S_B3")
    with SqlStore(data_dir, readers, tools, None) as store:
        m1, m2 = store.materialize(s1), store.materialize(s2)
        t1, t2 = m1.tables[0], m2.tables[0]
        m1_sh = SourceSql("S_B1", "bus01.ods", "ods", m1.db_path, (
            TableMeta(t1.name, "BUS01a", "sheet_row", t1.row_count, t1.columns, sheet_name="BUS01a"),
        ))
        m2_sh = SourceSql("S_B3", "bus03.ods", "ods", m2.db_path, (
            TableMeta(t2.name, "BUS03a_km", "sheet_row", t2.row_count, t2.columns, sheet_name="BUS03a_km"),
        ))
        hit = Hit(
            Chunk("S_B3", "bus03.ods", Piece(SheetRow("BUS03a_km", 5), "National Travel Survey average stage length", {})),
            SheetRow("BUS03a_km", 5),
            0.09,
            ScoreParts(exact_rank=1, id_rank=None, bm25_rank=1, mentioned_file=False, terms_matched=4, scanned=False, rrf=0.09),
            ("national", "travel", "survey", "stage"),
        )
        with SqlSession([("S1", m1_sh), ("S2", m2_sh)]) as sess:
            plan = rank_and_link_tables(
                sess.tables, "Which National Travel Survey stage length underlies the estimate?", sess,
                retrieval_hits=(hit,),
            )
            assert plan.ranked[0].source_id == "S_B3"


def test_r008_twin_disambiguation_prefers_matching_year_unit_or_area(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    s_mi = _src(data_dir, "bus_distance_mi.csv", b"region,distance,year\nNorth,120,2024\n", "S_MI")
    s_km = _src(data_dir, "bus_distance_km.csv", b"region,distance,year\nNorth,193,2024\n", "S_KM")
    with SqlStore(data_dir, readers, tools, None) as store:
        m_mi, m_km = store.materialize(s_mi), store.materialize(s_km)
        t_mi, t_km = m_mi.tables[0], m_km.tables[0]
        m_mi_u = SourceSql(m_mi.source_id, m_mi.original_file, "table", m_mi.db_path, (
            TableMeta(t_mi.name, t_mi.original_name, t_mi.locator_kind, t_mi.row_count, t_mi.columns,
                      title="Bus vehicle distance", unit="miles"),
        ))
        m_km_u = SourceSql(m_km.source_id, m_km.original_file, "table", m_km.db_path, (
            TableMeta(t_km.name, t_km.original_name, t_km.locator_kind, t_km.row_count, t_km.columns,
                      title="Bus vehicle distance", unit="kilometres"),
        ))
        with SqlSession([("S1", m_mi_u), ("S2", m_km_u)]) as sess:
            plan = rank_and_link_tables(sess.tables, "Total bus distance in kilometres in North 2024?", sess)
            assert plan.ranked[0].original_file == "bus_distance_km.csv"
            assert not plan.tied_twins


def test_r008_twin_tie_keeps_both_twins_and_reports_distinguishing_fields(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    s_23 = _src(data_dir, "emissions_2023.csv", b"sector,co2_t,edition\nTransport,500,2023\n", "S_23")
    s_24 = _src(data_dir, "emissions_2024.csv", b"sector,co2_t,edition\nTransport,480,2024\n", "S_24")
    with SqlStore(data_dir, readers, tools, None) as store:
        m23, m24 = store.materialize(s_23), store.materialize(s_24)
        with SqlSession([("S1", m23), ("S2", m24)]) as sess:
            plan = rank_and_link_tables(sess.tables, "What is transport co2_t?", sess)
            assert {"emissions_2023", "emissions_2024"} <= plan.tied_twins
            assert "emissions_2023.csv" in plan.twin_notes["emissions_2023"]
            assert "emissions_2024.csv" in plan.twin_notes["emissions_2024"]


def test_r008_column_ranking_prioritizes_question_relevant_and_structural_columns() -> None:
    cols = (
        ColumnMeta("_row", "INTEGER", "_row"),
        ColumnMeta("district", "TEXT", "District"),
        *(ColumnMeta(f"attr_{i:02d}", "REAL", f"Attribute {i}") for i in range(1, 16)),
        ColumnMeta("solar_capacity_kw", "REAL", "Solar Capacity", "kW"),
        ColumnMeta("geom_area_m2", "REAL", "geom_area_m2", "m²"),
    )
    full_cols, other_names = rank_table_columns(
        cols,
        "Total solar capacity in kW by district",
        max_full_cols=5,
        must_keep_names={"district"},
    )
    full_names = [c.name for c in full_cols]
    assert "_row" in full_names
    assert "district" in full_names
    assert "solar_capacity_kw" in full_names
    assert "geom_area_m2" in full_names
    assert len(full_cols) == 5
    # Zero hidden columns: every column appears either in full_cols or other_names!
    assert set(full_names) | set(other_names) == {c.name for c in cols}
    assert set(full_names).isdisjoint(other_names)


def test_r008_companion_excerpts_extract_relevant_non_guide_document_snippets(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "idx"
    readers, tools = load_reader_settings(), load_tool_settings()
    ret_cfg, packing = load_retrieval_settings(), load_packing_settings()
    s_csv = _src(data_dir, "bus_rev.csv", b"group,rev\nMetro,100\n", "S_CSV")
    s_doc = _src(
        data_dir, "bus_methodology.txt",
        (
            "Section 1: Overview of bus survey publication history and contact email.\n\n"
            "Section 2: Symbol [z] means not applicable and must NEVER be treated as zero in operating revenue tables.\n\n"
            "Section 3: Data are collected quarterly from licensed operators in thousands of pounds.\n"
        ).encode("utf-8"),
        "S_DOC",
    )
    s_guide = _src(data_dir, "SourceGuide.txt", b"Guide already shown in Guides section.\n", "S_GUIDE")
    aliases = (
        SourceAlias("S1", "S_CSV", "bus_rev.csv", "table", None, ()),
        SourceAlias("S2", "S_DOC", "bus_methodology.txt", "text", None, ()),
        SourceAlias("S3", "S_GUIDE", "SourceGuide.txt", "text", None, ()),
    )
    with IndexStore(data_dir, readers, ret_cfg, cache_dir, tools) as istore:
        with SqlStore(data_dir, readers, tools, None) as sql_store:
            m_csv = sql_store.materialize(s_csv)
            m_doc = sql_store.materialize(s_doc)
            excerpts, comp_texts = extract_companion_excerpts(
                "Can symbol [z] in operating revenue be treated as zero?",
                aliases,
                {"S_CSV": m_csv, "S_DOC": m_doc},
                {"S_CSV": s_csv, "S_DOC": s_doc, "S_GUIDE": s_guide},
                istore,
                packing,
                guide_ids={"S_GUIDE"},
                cfg=LinkingConfig(companion_max_tokens=200, companion_max_excerpts=2, companion_excerpt_chars=260),
            )
    assert "bus_methodology.txt" in excerpts
    assert "[z]" in excerpts and "not applicable" in excerpts
    assert "SourceGuide.txt" not in excerpts
    assert "S_DOC" in comp_texts and "S_GUIDE" in comp_texts and "S_CSV" not in comp_texts


def test_r008_linking_tokenizer_and_bm25_edge_cases() -> None:
    assert {"city", "bus", "αθήνα", "tokyo"} <= set(tokenize_linking("Cities buses Αθήνα Tokyo α ьь"))
    assert tokenize_linking("東京市民生活") == ["東京市民生"]
    assert bm25_field_scores([], [["a"]]) == [0.0]
    assert bm25_field_scores(["missing"], [["alpha"], []]) == [0.0, 0.0]
    assert bm25_field_scores(["alpha"], [["alpha"], []])[0] > 0.0
    assert rank_and_link_tables([], "anything").ranked == ()
    small_cols = (ColumnMeta("_row", "INTEGER", "_row"), ColumnMeta("a", "TEXT", "a"))
    full, rest = rank_table_columns(small_cols, "a", max_full_cols=5)
    assert len(full) == 2 and rest == []


def test_r008_linking_hits_member_tablerow_row_and_three_way_twins(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    s1 = _src(data_dir, "bus04ii.csv", b"region,kind,val\nNorth,A,1\n", "SA")
    s2 = _src(data_dir, "m_b.csv", b"region,kind,val\nSouth,B,2\n", "SB")
    s3 = _src(data_dir, "m_c.csv", b"region,kind,val\nEast,C,3\n", "SC")
    s_aux = _src(data_dir, "notes.csv", b"note\nHello\n", "SN")
    s_1c = _src(data_dir, "single.csv", b"onlycol\n1\n", "S1C")
    with SqlStore(data_dir, readers, tools, None) as store:
        ma, mb, mc, mn, m1c = (store.materialize(s) for s in (s1, s2, s3, s_aux, s_1c))
        t_n = mn.tables[0]
        mn_aux = SourceSql("SN", "notes.csv", "table", mn.db_path, (
            TableMeta(t_n.name, "Notes", t_n.locator_kind, t_n.row_count, t_n.columns),
        ))
        tb = mb.tables[0]
        mb_mem = SourceSql("SB", "pack.zip", "zip", mb.db_path, (
            TableMeta(tb.name, tb.original_name, "member_table_row", tb.row_count, tb.columns, member_path="inner/m_b.csv"),
        ))
        hits = (
            Hit(Chunk("SA", "bus04ii.csv", Piece(Row(1), "North", {})), Row(1), 0.0,
                ScoreParts(None, None, None, False, 0, False, 0.0), ()),
            Hit(Chunk("SB", "pack.zip", Piece(Member("inner/m_b.csv", TableRow("m_b", 1)), "South", {})),
                Member("inner/m_b.csv", TableRow("m_b", 1)), 0.05,
                ScoreParts(1, None, None, False, 1, False, 0.05), ("south",)),
            Hit(Chunk("SC", "m_c.csv", Piece(Row(1), "East", {})), Row(1), 0.02,
                ScoreParts(None, None, 1, False, 1, False, 0.02), ("east",)),
        )
        long_comp = {"SG": ("guide.txt", ("\n\n" + " ".join(f"bus04 token{i}" for i in range(150)),))}
        with SqlSession([("S1", ma), ("S2", mb_mem), ("S3", mc), ("S4", mn_aux), ("S5", m1c)]) as sess:
            plan = rank_and_link_tables(
                sess.tables, "val", sess,
                companion_texts=long_comp, retrieval_hits=hits,
                cfg=LinkingConfig(distinct_sample_rows=0, distinct_max_rows=0),
            )
            assert len(plan.ranked) == 5
            assert plan.scores["m_b"] > 0.0 and plan.scores["m_c"] > 0.0
            plan_cap = rank_and_link_tables(
                sess.tables, "north", sess,
                cfg=LinkingConfig(distinct_max_cols=1),
            )
            assert plan_cap.ranked[0].sql_name == "bus04ii"
            plan_zero = rank_and_link_tables(
                sess.tables, "val", session=None,
                companion_texts={"SG": ("empty.txt", ("   \n\n",))},
                retrieval_hits=(hits[0],),
            )
            assert len(plan_zero.ranked) == 5


def test_r008_companion_excerpts_edges_truncation_budget_fallback_and_problems(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "idx2"
    readers, tools = load_reader_settings(), load_tool_settings()
    ret_cfg, packing = load_retrieval_settings(), load_packing_settings()
    long_line = "Alpha beta gamma delta " * 25
    s_doc = _src(
        data_dir, "notes_long.txt",
        f"{long_line}\n{long_line}\nSecond line about emission factor methodology.\n".encode("utf-8"),
        "S_LONG",
    )
    s_empty = _src(data_dir, "blank.txt", b"   \n\n  ", "S_EMPTY")
    s_bad = Source("S_BAD", "sources/missing.txt", "test", "missing.txt", "pub", "CC0", 10, "0" * 64)
    aliases = (
        SourceAlias("S0", "S_PROB", "bad.bin", None, "unsupported", ()),
        SourceAlias("S1", "S_MISSING_KEY", "ghost.txt", "text", None, ()),
        SourceAlias("S2", "S_BAD", "missing.txt", "text", None, ()),
        SourceAlias("S3", "S_EMPTY", "blank.txt", "text", None, ()),
        SourceAlias("S4", "S_LONG", "notes_long.txt", "text", None, ()),
    )
    sources = {"S_BAD": s_bad, "S_EMPTY": s_empty, "S_LONG": s_doc}
    with IndexStore(data_dir, readers, ret_cfg, cache_dir, tools) as istore:
        tiny, _ = extract_companion_excerpts(
            "emission factor", aliases, {}, sources, istore, packing, guide_ids=set(),
            cfg=LinkingConfig(companion_max_tokens=5, companion_max_excerpts=2, companion_excerpt_chars=80),
        )
        assert tiny == ""
        fb, _ = extract_companion_excerpts(
            "unmatched xyzzy query", aliases, {}, sources, istore, packing, guide_ids=set(),
            cfg=LinkingConfig(companion_max_tokens=80, companion_max_excerpts=2, companion_excerpt_chars=80),
        )
        assert "notes_long.txt" in fb and "…" in fb
        off, _ = extract_companion_excerpts(
            "emission", aliases, {}, sources, istore, packing, guide_ids=set(),
            cfg=LinkingConfig(companion_max_tokens=0),
        )
        assert off == ""
        tight_cap, _ = extract_companion_excerpts(
            "alpha emission", aliases, {}, sources, istore, packing, guide_ids=set(),
            cfg=LinkingConfig(companion_max_tokens=30, companion_max_excerpts=4, companion_excerpt_chars=70),
        )
        assert "notes_long.txt" in tight_cap
        dedup_res, _ = extract_companion_excerpts(
            "alpha emission", aliases, {}, sources, istore, packing, guide_ids=set(),
            cfg=LinkingConfig(companion_max_tokens=200, companion_max_excerpts=4, companion_excerpt_chars=70),
        )
        assert dedup_res.count("notes_long.txt") == 2


def test_r008b_fix5_cyrillic_articled_words_match_latin_columns() -> None:
    """Point 5: Cyrillic articled words ('површината', 'паркот') must stem symmetrically with Latin columns."""
    q_toks = set(tokenize_linking("Колкава е површината на паркот?"))
    assert q_toks & set(tokenize_linking("povrsina_ha"))
    assert q_toks & set(tokenize_linking("parkovi"))
    cols = [
        ColumnMeta("id", "INTEGER", "id"),
        *(ColumnMeta(f"metric_{i}", "REAL", f"metric_{i}") for i in range(1, 14)),
        ColumnMeta("povrsina_ha", "REAL", "povrsina_ha"),
        ColumnMeta("parkovi", "TEXT", "parkovi"),
    ]
    full, other = rank_table_columns(cols, "Колкава е површината на паркот?", max_full_cols=4)
    full_names = {c.name for c in full}
    assert "povrsina_ha" in full_names and "parkovi" in full_names
    assert "povrsina_ha" not in other and "parkovi" not in other


def test_r008b_fix6_untied_twin_keeps_diff_note_when_question_names_year(tmp_path: Path) -> None:
    """Point 6: Even when question names 2023 (untied twins), BOTH trees_2023 and trees_2022 keep twin diff notes."""
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    s22 = _src(data_dir, "trees_2022.csv", b"species,height_m,district\nOak,12,Centar\n", "ST22")
    s23 = _src(data_dir, "trees_2023.csv", b"species,height_m,district\nOak,14,Centar\n", "ST23")
    with SqlStore(data_dir, readers, tools, None) as store:
        mats = [("S1", store.materialize(s22)), ("S2", store.materialize(s23))]
        with SqlSession(mats) as sess:
            plan = rank_and_link_tables(sess.tables, "Average tree height in 2023?", sess)
            assert plan.ranked[0].sql_name == "trees_2023"
            assert "trees_2022" not in plan.tied_twins
            assert "trees_2022" in plan.twin_notes and "trees_2023" in plan.twin_notes["trees_2022"]
            assert "trees_2023" in plan.twin_notes and "trees_2022" in plan.twin_notes["trees_2023"]


def test_r008b_value_match_edge_cases(tmp_path: Path) -> None:
    from genai_skopje.sql.linking import _value_match_score, match_table_column_values

    assert _value_match_score("   ", "test", "test", {"test"}, is_low_card=True) == (0, 0)
    assert _value_match_score("ab", "ab", "ab", {"ab"}, is_low_card=True) == (0, 0)
    assert _value_match_score("North East Corridor", "east corridor", "east corridor", {"east", "corridor"}, is_low_card=False) == (0, 2)
    assert _value_match_score("1234", "year 1234", "year 1234", {"year", "1234"}, is_low_card=False) == (0, 0)
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    s = _src(
        data_dir, "edge.csv",
        b"c1,c2,c3,c4\n,val_a,b1,d1\n,val_b,b2,d2\n,val_c,b3,d3\n,val_d,b4,d4\n",
        "SE",
    )
    with SqlStore(data_dir, readers, tools, None) as store:
        mat = store.materialize(s)
        with SqlSession([("S1", mat)]) as sess:
            st = sess.tables[0]
            assert match_table_column_values(st, "val_a", None) == ({}, {})
            assert match_table_column_values(
                st, "val_a", sess, LinkingConfig(distinct_sample_rows=0, distinct_max_rows=1),
            ) == ({}, {})
            assert match_table_column_values(
                st, "val_a", sess, LinkingConfig(distinct_max_cols=0, value_match_scan_max_cols=0),
            ) == ({}, {})
            lc, vm = match_table_column_values(
                st, "val_a", sess, LinkingConfig(value_match_scan_max_cols=2, distinct_max_cols=1, value_match_max_samples=2),
            )
            assert "c2" in vm and vm["c2"][0] == "val_a" and len(vm["c2"]) == 2 and len(lc) == 1
            assert sess.sample_column_values(st.sql_name, "c2", max_values=0) == ((), False)


def test_pkg_a_a_source_boost_raises_the_tables_of_its_source_on_a_near_tie(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    sa = _src(data_dir, "tab_a.csv", b"key,amount\nA,10\n", "SA")
    sb = _src(data_dir, "tab_b.csv", b"key,amount\nB,20\n", "SB")
    with SqlStore(data_dir, readers, tools, None) as store:
        ma, mb = store.materialize(sa), store.materialize(sb)
        with SqlSession([("S1", ma), ("S2", mb)]) as sess:
            plain = rank_and_link_tables(sess.tables, "What is the amount?", sess)
            boosted = rank_and_link_tables(sess.tables, "What is the amount?", sess, source_boost={"SB": 0.25})
            zero = rank_and_link_tables(sess.tables, "Count the rows.", sess, source_boost={"SB": 0.25})

    assert [t.source_id for t in plain.ranked] == ["SA", "SB"]
    assert [t.source_id for t in boosted.ranked] == ["SB", "SA"]
    assert abs(boosted.scores["tab_b"] - plain.scores["tab_b"] * 1.25) <= 1e-5
    # A table with no score of its own gets none from the boost.
    assert zero.scores["tab_b"] == 0.0 and [t.source_id for t in zero.ranked] == ["SA", "SB"]
