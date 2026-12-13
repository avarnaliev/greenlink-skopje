"""Tests for Package C shape improvements: GTFS key indexes (C3) and long-table notes/wide views (C1)."""

import hashlib
import io
import sqlite3
import zipfile
from contextlib import closing
from pathlib import Path

import pytest

from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Source
from genai_skopje.sql.engine import SqlSession
from genai_skopje.sql.store import ColumnMeta, SqlStore
from genai_skopje.tools.config import load_tool_settings


def _make_source(data_dir: Path, rel: str, raw: bytes, source_id: str = "SRC_GTFS") -> Source:
    rel_path = f"sources/{rel.lstrip('/')}"
    full = data_dir / rel_path
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    return Source(
        source_id=source_id,
        file=rel_path,
        source_set="test",
        original_file=full.name,
        publisher="pub",
        licence="CC0",
        bytes=len(raw),
        sha256=digest,
    )


def _build_synthetic_gtfs_zip(*, n_trips: int = 2500, stops_per_trip: int = 28, r1_trips: int = 40) -> bytes:
    """Builds a synthetic GTFS archive with 95-char trip_id values, >6 _id columns, and <50-row lookup tables."""
    prefix = "NTX:Trip:Operator:Line:" + ("X" * 66) + ":"
    assert len(f"{prefix}00001") == 95

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        routes_rows = ["route_id,agency_id,route_short_name,route_long_name,route_type"]
        for r_idx in range(1, 16):
            routes_rows.append(f"R{r_idx},AG1,{r_idx * 10},Route Line {r_idx},3")
        zf.writestr("routes.txt", "\n".join(routes_rows) + "\n")

        cal_rows = ["service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date"]
        cd_rows = ["service_id,date,exception_type"]
        for c_idx in range(1, 16):
            svc_name = "SVC_WD" if c_idx == 1 else ("SVC_WE" if c_idx == 2 else f"SVC_{c_idx:02d}")
            cal_rows.append(f"{svc_name},1,1,1,1,1,0,0,20260101,20261231")
            cd_rows.append(f"{svc_name},202605{c_idx:02d},2")
        zf.writestr("calendar.txt", "\n".join(cal_rows) + "\n")
        zf.writestr("calendar_dates.txt", "\n".join(cd_rows) + "\n")

        stops_rows = ["stop_id,stop_name,stop_lat,stop_lon"]
        for s_idx in range(1, 21):
            stops_rows.append(f"ST_{s_idx:02d},Station {s_idx},41.99{s_idx:02d},21.43{s_idx:02d}")
        zf.writestr("stops.txt", "\n".join(stops_rows) + "\n")

        # Put 6 auxiliary *_id columns ahead of route_id, service_id, trip_id, and stop_id so legacy
        # index_max_cols=6 / index_large_max_cols=3 and max_lens>80 would skip every GTFS join key.
        trips_rows = [
            "block_id,shape_id,wheelchair_id,bikes_id,pattern_id,operator_id,route_id,service_id,trip_id,trip_headsign"
        ]
        st_rows = [
            "pickup_id,dropoff_id,timepoint_id,fare_id,zone_id,platform_id,"
            "trip_id,stop_id,stop_sequence,arrival_time,departure_time"
        ]
        for t_idx in range(1, n_trips + 1):
            tid = f"{prefix}{t_idx:05d}"
            rid = "R1" if t_idx <= r1_trips else "R2"
            svc = "SVC_WD" if (t_idx % 5) != 0 else "SVC_WE"
            trips_rows.append(f"B{t_idx},SH{t_idx % 7},1,1,P{t_idx % 11},OP1,{rid},{svc},{tid},Centre")
            for seq in range(1, stops_per_trip + 1):
                stop_id = f"ST_{((t_idx + seq) % 20) + 1:02d}"
                st_rows.append(
                    f"0,0,1,F1,Z1,PL1,{tid},{stop_id},{seq},08:{seq:02d}:00,08:{seq:02d}:30"
                )
        zf.writestr("trips.txt", "\n".join(trips_rows) + "\n")
        zf.writestr("stop_times.txt", "\n".join(st_rows) + "\n")
    return buf.getvalue()


def _explain_detail(conn: sqlite3.Connection, sql: str) -> str:
    return " | ".join(str(row[-1]) for row in conn.execute(f"EXPLAIN QUERY PLAN {sql}").fetchall())


def test_create_gtfs_indexes_unit_and_non_gtfs_noop() -> None:
    from genai_skopje.sql.shape import create_gtfs_indexes

    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute('CREATE TABLE parks (_row INTEGER, park_name TEXT, trees INTEGER)')
        conn.execute("INSERT INTO parks VALUES (1, 'Central', 50)")
        cols_plain = (
            ColumnMeta("_row", "INTEGER"),
            ColumnMeta("park_name", "TEXT"),
            ColumnMeta("trees", "INTEGER"),
        )
        assert create_gtfs_indexes(conn, "parks", cols_plain) == 0
        idxs_plain = conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'").fetchall()
        assert idxs_plain == []

        conn.execute(
            'CREATE TABLE stop_times (_row INTEGER, "Trip_ID" TEXT, "Stop_ID" TEXT, "Stop_Sequence" INTEGER)'
        )
        conn.executemany(
            "INSERT INTO stop_times VALUES (?, ?, ?, ?)",
            [(i, f"T{i}", f"S{i % 3}", 1) for i in range(1, 25)],
        )
        cols_st = (
            ColumnMeta("_row", "INTEGER"),
            ColumnMeta("Trip_ID", "TEXT"),
            ColumnMeta("Stop_ID", "TEXT"),
            ColumnMeta("Stop_Sequence", "INTEGER"),
        )
        created = create_gtfs_indexes(conn, "stop_times", cols_st)
        assert created == 2
        idx_defs = conn.execute(
            "SELECT name, sql FROM sqlite_master WHERE type = 'index' AND tbl_name = 'stop_times'"
        ).fetchall()
        assert len(idx_defs) == 2
        assert {name for name, _ in idx_defs} == {
            "idx_gtfs_stop_times_stop_id",
            "idx_gtfs_stop_times_trip_id_stop_sequence",
        }
        assert "SEARCH" in _explain_detail(conn, 'SELECT _row FROM stop_times WHERE "Trip_ID" = \'T1\'')
        for _, ddl in idx_defs:
            assert "WHERE" not in ddl.upper()
        stat_tbls = conn.execute("SELECT name FROM sqlite_master WHERE name = 'sqlite_stat1'").fetchall()
        assert stat_tbls == []


def test_gtfs_indexes_accelerate_95char_trip_joins_small_tables_and_memory_overflow(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers = load_reader_settings()
    tools = load_tool_settings()
    gtfs_src = _make_source(data_dir, "gtfs.zip", _build_synthetic_gtfs_zip(), "S_GTFS")

    # Larger dummy source (80,000 rows) so with max_attach_sources=1 the GTFS source overflows into :memory:.
    big_csv = "k,v\n" + "".join(f"{i},{i * 2}\n" for i in range(80_000))
    big_src = _make_source(data_dir, "big.csv", big_csv.encode("utf-8"), "S_BIG")

    with (
        SqlStore(data_dir, readers, tools, None, gtfs_indexes=True) as store_on,
        SqlStore(data_dir, readers, tools, None, gtfs_indexes=False) as store_off,
    ):
        assert store_on._cache_key(gtfs_src, "zip") != store_off._cache_key(gtfs_src, "zip")
        mat = store_on.materialize(gtfs_src)
        assert mat.db_path is not None

        with closing(sqlite3.connect(f"{mat.db_path.as_uri()}?mode=ro", uri=True)) as ro_conn:
            for tbl, col_expr in (
                ("stop_times", "trip_id = 'X'"),
                ("stop_times", "trip_id = 'X' AND stop_sequence = 2"),
                ("stop_times", "stop_id = 'ST_01'"),
                ("stops", "stop_id = 'ST_01'"),
                ("trips", "service_id = 'SVC_WD'"),
                ("trips", "route_id = 'R1'"),
                ("routes", "route_id = 'R1'"),
                ("calendar", "service_id = 'SVC_WD'"),
                ("calendar_dates", "service_id = 'SVC_WD' AND date = 20260501"),
            ):
                plan = _explain_detail(ro_conn, f"SELECT _row FROM {tbl} WHERE {col_expr}")
                assert "SEARCH" in plan and "INDEX" in plan, f"{tbl} ({col_expr}) plan was: {plan}"
            seq_plan = _explain_detail(
                ro_conn, "SELECT stop_id FROM stop_times WHERE trip_id = 'X' AND stop_sequence = 2"
            )
            assert "stop_sequence" in seq_plan
            cd_plan = _explain_detail(
                ro_conn, "SELECT exception_type FROM calendar_dates WHERE service_id = 'SVC_WD' AND date = 20260501"
            )
            assert "date" in cd_plan

        # Attached DB execution within 350,000 VM steps.
        with SqlSession([("S1", mat)], execute_max_vm_steps=350_000, gtfs_indexes=True) as sess:
            res = sess.execute("SELECT COUNT(*) FROM trips JOIN stop_times USING (trip_id) WHERE route_id = 'R1'")
            assert res.ok, res.error_message
            assert res.rows == ((1_120,),)
            res_view = sess.execute("SELECT SUM(stop_count) FROM gtfs_trips WHERE route_id = 'R1'")
            assert res_view.ok, res_view.error_message
            assert res_view.rows == ((1_120,),)

        # Overflow :memory: execution (max_attach_sources=1 attaches S_BIG, copying S_GTFS into :memory:).
        mat_big = store_on.materialize(big_src)
        with SqlSession(
            [("S_BIG", mat_big), ("S_GTFS", mat)],
            max_attach_sources=1,
            execute_max_vm_steps=350_000,
            gtfs_indexes=True,
        ) as ov_sess:
            ov_res = ov_sess.execute("SELECT COUNT(*) FROM trips JOIN stop_times USING (trip_id) WHERE route_id = 'R1'")
            assert ov_res.ok, ov_res.error_message
            assert ov_res.rows == ((1_120,),)
            assert ov_sess._conn is not None
            ov_plan = _explain_detail(
                ov_sess._conn,
                "SELECT COUNT(*) FROM trips JOIN stop_times USING (trip_id) WHERE route_id = 'R1'",
            )
            assert "SEARCH" in ov_plan and "INDEX" in ov_plan


def test_gtfs_indexes_false_matches_baseline_4904b72(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers = load_reader_settings()
    tools = load_tool_settings()
    gtfs_src = _make_source(data_dir, "gtfs.zip", _build_synthetic_gtfs_zip(), "S_GTFS")

    with SqlStore(data_dir, readers, tools, None, gtfs_indexes=False) as store_off:
        mat_off = store_off.materialize(gtfs_src)
        assert mat_off.db_path is not None
        with closing(sqlite3.connect(f"{mat_off.db_path.as_uri()}?mode=ro", uri=True)) as ro_conn:
            routes_idxs = ro_conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND tbl_name = 'routes'"
            ).fetchall()
            assert routes_idxs == []
            gtfs_idxs = ro_conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'index' AND name LIKE 'idx_gtfs_%'"
            ).fetchall()
            assert gtfs_idxs == []

        with SqlSession([("S1", mat_off)], execute_max_vm_steps=350_000, gtfs_indexes=False) as sess_off:
            res_join = sess_off.execute(
                "SELECT COUNT(*) FROM trips JOIN stop_times USING (trip_id) WHERE route_id = 'R1'"
            )
            assert not res_join.ok
            assert res_join.error_code == "timeout"


def test_long_tables_subcase_a1_pure_year_rows_and_period_formats(tmp_path: Path) -> None:
    from genai_skopje.packing import load_packing_settings
    from genai_skopje.sql.schema import render_schema

    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()

    rows_yr = ["year,wales,england"] + [f"{y},{100 + (y - 2005) * 2},{800 + (y - 2005) * 5}" for y in range(2005, 2026)]
    s_yr = _make_source(data_dir, "journeys.csv", ("\n".join(rows_yr) + "\n").encode("utf-8"), "S_YR")

    rows_q = ["period,ridership\n2022-23,140.5\n2023/24,152.0\n2024 Q1,39.2\n2024 Q2,41.8\n"]
    s_per = _make_source(data_dir, "quarterly.csv", "".join(rows_q).encode("utf-8"), "S_PER")

    with SqlStore(data_dir, readers, tools, None) as store:
        m_yr = store.materialize(s_yr)
        m_per = store.materialize(s_per)
        with SqlSession([("S1", m_yr), ("S2", m_per)]) as sess:
            assert "journeys" in sess.long_tables
            info_yr = sess.long_tables["journeys"]
            assert info_yr.kind == "year_rows"
            assert info_yr.entity_cols == ()
            assert info_yr.key_col == "year"
            assert info_yr.value_cols == ("wales", "england")
            assert info_yr.wide_view_name == ""
            assert sess.helper_views == ()

            assert "quarterly" in sess.long_tables
            assert sess.long_tables["quarterly"].kind == "year_rows"
            assert sess.long_tables["quarterly"].key_col == "period"

            rs = render_schema(
                sess,
                "Compare Wales journeys between 2014 and 2025.",
                packing,
                max_tokens=3000,
                sample_rows=2,
            )
            assert "years are rows in column year" in rs.text
            assert "2005" in rs.text and "2014" in rs.text and "2025" in rs.text
            assert "do NOT invent year columns" in rs.text
            assert "WHERE year =" in rs.text


def test_long_tables_subcase_a2_panel_wide_view_and_232e8d0_invariant(tmp_path: Path) -> None:
    from genai_skopje.packing import load_packing_settings
    from genai_skopje.sql.schema import render_schema

    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()

    panel_lines = ["region,year,emissions"]
    for reg, base in (("North", 100.0), ("South", 200.0), ("East", 150.0)):
        for yr in (2021, 2022, 2023, 2024):
            panel_lines.append(f"{reg},{yr},{base + (yr - 2021) * 10.0}")
    s_pan = _make_source(data_dir, "emissions.csv", ("\n".join(panel_lines) + "\n").encode("utf-8"), "S_PAN")

    # Two-entity, two-measure panel + wide-column pruning test (>28 columns via extra metadata columns).
    two_lines = ["region,sector,year,imports,exports"]
    for reg in ("North", "South"):
        for sec in ("Grid", "Heat"):
            for yr in (2022, 2023):
                two_lines.append(f"{reg},{sec},{yr},{10 + (yr - 2022)},{20 + (yr - 2022)}")
    s_two = _make_source(data_dir, "trade.csv", ("\n".join(two_lines) + "\n").encode("utf-8"), "S_TWO")

    with SqlStore(data_dir, readers, tools, None) as store:
        m_pan = store.materialize(s_pan)
        m_two = store.materialize(s_two)
        with SqlSession([("S1", m_pan), ("S2", m_two)]) as sess:
            info = sess.long_tables["emissions"]
            assert info.kind == "year_rows"
            assert info.entity_cols == ("region",)
            assert info.key_col == "year"
            assert info.wide_view_name == "emissions_wide"
            assert info.wide_view_cols == (
                "region", "emissions_2021", "emissions_2022", "emissions_2023", "emissions_2024"
            )

            info2 = sess.long_tables["trade"]
            assert info2.entity_cols == ("region", "sector")
            assert info2.wide_view_name == "trade_wide"
            assert "imports_2022" in info2.wide_view_cols and "exports_2023" in info2.wide_view_cols

            # Querying the wide view directly computes year-over-year changes without self-joins.
            res = sess.execute(
                "SELECT region, emissions_2024 - emissions_2021 AS diff "
                "FROM emissions_wide WHERE region = 'South'"
            )
            assert res.ok and res.rows == (("South", 30.0),)

            # Typo on wide view column includes wide view columns in error hint via _known_schema_map().
            bad = sess.execute("SELECT emissions_2099 FROM emissions_wide")
            assert not bad.ok and bad.error_code == "no_such_column"
            assert "emissions_wide(" in bad.error_message and "emissions_2024" in bad.error_message

            # 232e8d0 invariant: without GTFS views, Table blocks come BEFORE Helper views:!
            rs = render_schema(sess, "Change in South emissions from 2021 to 2024", packing, max_tokens=3000, sample_rows=2)
            assert rs.text.startswith("Table ")
            assert rs.text.index("Table ") < rs.text.index("Helper views:")
            assert "emissions_wide" in rs.text


def test_long_tables_pattern_b_ifc_eav_wide_view_and_auto_provenance(tmp_path: Path) -> None:
    from genai_skopje.locators import evidence_problem
    from genai_skopje.packing import load_packing_settings
    from genai_skopje.sql.schema import render_schema

    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()

    ifc_text = (
        "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
        "#1=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);\n"
        "#2=IFCSIUNIT(*,.AREAUNIT.,$,.SQUARE_METRE.);\n"
        "#3=IFCSIUNIT(*,.VOLUMEUNIT.,$,.CUBIC_METRE.);\n"
        "#4=IFCUNITASSIGNMENT((#1,#2,#3));\n"
        "#10=IFCPROJECT('0P',$,'Clinic',$,$,$,$,$,#4);\n"
        "#20=IFCWALL('0W1',$,'Wall A',$,$,$,$,'WA');\n"
        "#21=IFCWALL('0W2',$,'Wall B',$,$,$,$,'WB');\n"
        "#30=IFCELEMENTQUANTITY('0Q1',$,'Qto_WallBaseQuantities',$,$,(#31,#32,#33));\n"
        "#31=IFCQUANTITYLENGTH('Height',$,$,3.2,$);\n"
        "#32=IFCQUANTITYAREA('NetSideArea',$,$,24.0,$);\n"
        "#33=IFCQUANTITYVOLUME('NetVolume',$,$,4.8,$);\n"
        "#34=IFCRELDEFINESBYPROPERTIES('0R1',$,$,$,(#20),#30);\n"
        "#40=IFCELEMENTQUANTITY('0Q2',$,'Qto_WallBaseQuantities',$,$,(#41,#42,#43));\n"
        "#41=IFCQUANTITYLENGTH('Height',$,$,2.4,$);\n"
        "#42=IFCQUANTITYAREA('NetSideArea',$,$,18.0,$);\n"
        "#43=IFCQUANTITYVOLUME('NetVolume',$,$,3.6,$);\n"
        "#44=IFCRELDEFINESBYPROPERTIES('0R2',$,$,$,(#21),#40);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    s_ifc = _make_source(data_dir, "clinic.ifc", ifc_text.encode("utf-8"), "S_IFC")

    # Single-entity EAV with unit column (verifies unit symbols are never mistaken for key column K).
    s_one = _make_source(
        data_dir,
        "bridge_specs.csv",
        b"bridge_id,metric_name,val,unit\nB1,Span,120.0,m\nB1,Clearance,18.5,m\nB1,DeckArea,1440.0,m2\n",
        "S_ONE",
    )

    with SqlStore(data_dir, readers, tools, None) as store:
        m_ifc = store.materialize(s_ifc)
        m_one = store.materialize(s_one)
        with SqlSession([("S1", m_ifc), ("S2", m_one)]) as sess:
            assert "ifc_entities" not in sess.long_tables
            assert "ifc_quantities" in sess.long_tables
            q_info = sess.long_tables["ifc_quantities"]
            assert q_info.kind == "eav"
            assert q_info.key_col == "quantity_name"
            assert q_info.wide_view_name == "ifc_quantities_wide"
            assert {"height", "netsidearea", "netvolume"} <= set(q_info.wide_view_cols)

            b_info = sess.long_tables["bridge_specs"]
            assert b_info.kind == "eav"
            assert b_info.key_col == "metric_name"
            assert b_info.wide_view_name == "bridge_specs_wide"

            res = sess.execute(
                "SELECT e.name, q.netsidearea "
                "FROM ifc_entities e JOIN ifc_quantities_wide q USING (entity_id) "
                "WHERE q.height > 3.0"
            )
            assert res.ok and res.rows == (("Wall A", 24.0),)
            ev = sess.evidence_lines({"S_IFC": s_ifc, "S_ONE": m_one and s_one}, max_citations=5, max_claim_chars=180)
            assert len(ev) >= 1
            for line in ev:
                assert evidence_problem(line, {"S_IFC": s_ifc, "S_ONE": s_one}, data_dir, readers) is None

            rs = render_schema(sess, "NetSideArea of walls with Height above 3m", packing, max_tokens=3000, sample_rows=2)
            assert "one row per (" in rs.text
            assert "WHERE quantity_name =" in rs.text
            assert "ifc_quantities_wide" in rs.text


def test_long_tables_duplicate_keys_thresholds_pruning_and_no_false_positives(tmp_path: Path) -> None:
    from genai_skopje.packing import load_packing_settings
    from genai_skopje.sql.schema import render_schema

    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()

    # 1. Duplicate (region, year) row -> keeps long-table Note, skips lossy _wide view!
    dup_rows = [
        "region,year,emissions",
        *(f"North,{y},{100 + y - 2015}" for y in range(2015, 2025)),
        *(f"South,{y},{200 + y - 2015}" for y in range(2015, 2025)),
        "North,2020,999",  # duplicate (North, 2020)!
    ]
    s_dup = _make_source(data_dir, "dup_panel.csv", ("\n".join(dup_rows) + "\n").encode("utf-8"), "S_DUP")

    # 2. Ordinary entity tables -> ZERO false positives!
    s_bldg = _make_source(
        data_dir,
        "buildings.csv",
        b"building_name,district,year_built,height_m\n"
        b"Tower A,Centar,2005,45.0\nTower B,Centar,2010,52.0\nTower C,Karpos,2005,38.0\nTower D,Karpos,2010,41.0\n",
        "S_BLDG",
    )
    s_trees = _make_source(
        data_dir,
        "trees.csv",
        b"tree_id,park,species,height_m\n1,Central,Oak,12.5\n2,Central,Pine,15.0\n3,River,Oak,10.0\n4,River,Pine,14.2\n",
        "S_TREES",
    )
    s_coords = _make_source(
        data_dir,
        "sensors.csv",
        b"zone,pollutant,lat,lon,reading\n"
        b"North,NO2,41.991,21.431,32.1\nNorth,PM10,41.992,21.432,45.0\n"
        b"South,NO2,41.981,21.421,28.4\nSouth,PM10,41.982,21.422,39.7\n",
        "S_COORD",
    )

    # 3. Wide 32-column long table (ensures E, K, V stay in must_keep_cols when pruned) + compact Other tables tag.
    aux_hdr = ",".join(f"meta_{j}" for j in range(1, 30))
    aux_vals = ",".join("txt" for _ in range(29))
    wide_long = (
        f"region,{aux_hdr},year,tonnes\n"
        f"North,{aux_vals},2022,50\nNorth,{aux_vals},2023,55\n"
        f"South,{aux_vals},2022,70\nSouth,{aux_vals},2023,75\n"
    )
    s_wlong = _make_source(data_dir, "waste_long.csv", wide_long.encode("utf-8"), "S_WLONG")

    with SqlStore(data_dir, readers, tools, None) as store:
        m_dup = store.materialize(s_dup)
        m_bldg = store.materialize(s_bldg)
        m_trees = store.materialize(s_trees)
        m_coords = store.materialize(s_coords)
        m_wlong = store.materialize(s_wlong)

        with SqlSession([("S1", m_dup), ("S2", m_bldg), ("S3", m_trees), ("S4", m_coords), ("S5", m_wlong)]) as sess:
            assert "dup_panel" in sess.long_tables
            assert sess.long_tables["dup_panel"].wide_view_name == ""
            assert "buildings" not in sess.long_tables
            assert "trees" not in sess.long_tables
            assert "sensors" not in sess.long_tables
            assert "waste_long" in sess.long_tables
            assert sess.long_tables["waste_long"].wide_view_name == "waste_long_wide"

            rs_dup = render_schema(sess, "dup_panel North 2020", packing, max_tokens=3000, sample_rows=1)
            assert "years are rows in column year" in rs_dup.text
            assert "dup_panel_wide" not in rs_dup.text

            # Pruned wide long table keeps region, year, tonnes visible; compact mode shows short long-table tag.
            rs_pruned = render_schema(
                sess, "waste_long meta_1", packing, max_tokens=600, sample_rows=1, schema_max_full_tables=1
            )
            assert "Table waste_long " in rs_pruned.text
            assert "region" in rs_pruned.text and "year" in rs_pruned.text and "tonnes" in rs_pruned.text
            assert "Other tables:" in rs_pruned.text and "long table:" in rs_pruned.text

        # Thresholds: long_view_max_rows=2 and long_table_views=False suppress _wide view while keeping Note.
        with SqlSession([("S5", m_wlong)], long_view_max_rows=2) as sess_cap:
            assert "waste_long" in sess_cap.long_tables
            assert sess_cap.long_tables["waste_long"].wide_view_name == ""
            assert sess_cap.helper_views == ()
        with SqlSession([("S5", m_wlong)], long_table_views=False) as sess_noview:
            assert "waste_long" in sess_noview.long_tables
            assert sess_noview.helper_views == ()


def test_long_tables_false_matches_baseline_4904b72(tmp_path: Path) -> None:
    from genai_skopje.packing import load_packing_settings
    from genai_skopje.sql.schema import render_schema

    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()
    csv_raw = b"region,year,emissions\nNorth,2022,100\nNorth,2023,110\nSouth,2022,200\nSouth,2023,215\n"
    s_pan = _make_source(data_dir, "emissions.csv", csv_raw, "S_PAN")

    with SqlStore(data_dir, readers, tools, None) as store:
        mat = store.materialize(s_pan)
        with SqlSession([("S1", mat)], long_tables=False) as sess_off:
            assert sess_off.long_tables == {}
            assert sess_off.helper_views == ()
            rs = render_schema(sess_off, "emissions in North", packing, max_tokens=2000, sample_rows=2)
            assert "Note:" not in rs.text
            assert "emissions_wide" not in rs.text
            assert "Helper views:" not in rs.text


def test_shape_long_table_edge_cases_and_note_formatting(tmp_path: Path) -> None:
    import json
    from genai_skopje.sql.engine import SessionTable
    from genai_skopje.sql.shape import (
        LongTableInfo,
        analyze_long_tables,
        format_long_table_note,
        register_wide_views,
    )
    from genai_skopje.sql.store import TableMeta

    # 1. EAV note with >8 distinct keys formats "... (+N more)" and prioritizes question-mentioned key.
    info_10k = LongTableInfo(
        sql_name="metrics",
        kind="eav",
        entity_cols=("site",),
        key_col="metric",
        key_sql_type="TEXT",
        value_cols=("val",),
        distinct_keys=tuple(f"M{i}" for i in range(1, 11)),
    )
    note_10k = format_long_table_note(info_10k, "What is M9 at site A?")
    assert "M9" in note_10k and "(+2 more)" in note_10k

    # 2. Surrogate `id` counter (1..N), non-surrogate duplicate `seq` (1,1..), INTEGER `region_code` entity,
    #    all-NULL numeric col, prose/numeric/unit text cols, sparse NULLs in entity, 2-entity combo, and GeoJSON skip.
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    surr_rows = [b"id,seq,region_code,sub_group,opt_grp,sparse_note,prose,num_txt,uom_col,metric_name,empty_num,val"]
    idx_s = 0
    for rc in (101, 102):
        for sa in ("East", "West"):
            for m_idx, m_name in enumerate(("Height", "Width", "Depth")):
                idx_s += 1
                og_val = b"" if idx_s == 12 else sa.encode("utf-8")
                sp_val = b"x" if idx_s == 1 else b""
                pr_val = (b"A" if rc == 101 else b"B") * 65
                nt_val = b"12.5" if m_idx == 0 else b"lbl"
                um_val = b"m" if m_idx == 0 else b"km"
                surr_rows.append(
                    f"{idx_s},{(idx_s + 1) // 2},{rc},{sa},".encode("utf-8")
                    + og_val + b"," + sp_val + b"," + pr_val + b"," + nt_val + b"," + um_val
                    + f",{m_name},,{10.0 + idx_s}".encode("utf-8")
                )
    s_surr = _make_source(data_dir, "surrogate_eav.csv", b"\n".join(surr_rows) + b"\n", "S_SURR")
    s_two_row_one = _make_source(
        data_dir, "two_row.csv", b"site,metric,val\nS1,Height,10\nS1,Width,20\n", "S_2R"
    )
    s_sparse_yr = _make_source(
        data_dir,
        "sparse_yr.csv",
        b"firm,year,rev\nF1,2020,10\nF2,2021,20\nF3,2020,30\nF4,2021,40\nF5,2020,50\nF1,2021,15\n",
        "S_SYR",
    )
    gj_raw = json.dumps({
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "properties": {"cat": "A", "v": 1}, "geometry": {"type": "Point", "coordinates": [1, 2]}},
            {"type": "Feature", "properties": {"cat": "B", "v": 2}, "geometry": {"type": "Point", "coordinates": [3, 4]}},
        ],
    }).encode("utf-8")
    s_gj = _make_source(data_dir, "pts.geojson", gj_raw, "S_GJ")

    with SqlStore(data_dir, readers, tools, None) as store:
        m_surr = store.materialize(s_surr)
        m_2r = store.materialize(s_two_row_one)
        m_syr = store.materialize(s_sparse_yr)
        m_gj = store.materialize(s_gj)
        with SqlSession([("S1", m_surr), ("S2", m_2r), ("S3", m_syr), ("S4", m_gj)]) as sess:
            assert "surrogate_eav" in sess.long_tables
            assert sess.long_tables["surrogate_eav"].entity_cols == ("region_code", "sub_group")
            assert sess.long_tables["surrogate_eav"].key_col == "metric_name"
            assert "two_row" not in sess.long_tables
            assert "sparse_yr" not in sess.long_tables
            assert "pts" not in sess.long_tables

    # 3. Direct unit checks on analyze_long_tables & register_wide_views edge guards:
    #    - 2-col table (<3 cols), sample_limit=1 (<2 rows), >_MAX_WIDE_COLS, >50% NULL values, view name collision!
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE TABLE tiny2 (_row INTEGER, val REAL)")
        conn.execute("INSERT INTO tiny2 VALUES (1, 1.0), (2, 2.0)")
        st_tiny2 = SessionTable(
            "tiny2", "S1", "SRC1", "tiny2.csv",
            TableMeta("tiny2", "tiny2", "csv_row", 2, (ColumnMeta("_row", "INTEGER"), ColumnMeta("val", "REAL"))),
        )
        conn.execute("CREATE TABLE panel (_row INTEGER, reg TEXT, yr INTEGER, v1 REAL, v2 REAL)")
        for idx, (r, y, v1, v2) in enumerate([
            ("A", 2020, None, None), ("A", 2021, None, None), ("B", 2020, 1.0, 2.0), ("B", 2021, None, None),
        ], start=1):
            conn.execute("INSERT INTO panel VALUES (?, ?, ?, ?, ?)", (idx, r, y, v1, v2))
        st_panel = SessionTable(
            "panel", "S1", "SRC1", "panel.csv",
            TableMeta("panel", "panel", "csv_row", 4, (
                ColumnMeta("_row", "INTEGER"), ColumnMeta("reg", "TEXT"), ColumnMeta("yr", "INTEGER"),
                ColumnMeta("v1", "REAL"), ColumnMeta("v2", "REAL"),
            )),
        )
        assert analyze_long_tables(conn, [st_tiny2]) == {}
        assert analyze_long_tables(conn, [st_panel], long_tables=False) == {}
        assert analyze_long_tables(conn, [st_panel], sample_limit=1) == {}
        # >50% NULL numeric rows -> register_wide_views skips creating view!
        lmap_null = {"panel": LongTableInfo("panel", "year_rows", ("reg",), "yr", "INTEGER", ("v1",), ("2020", "2021"))}
        assert register_wide_views(conn, [st_panel], lmap_null, used_names=set()) == []

        # Fix values to non-null and check: long_max_keys cap, >48 wide cols cap, and _wide_2 collision suffix!
        conn.execute("UPDATE panel SET v1 = 10.0, v2 = 20.0")
        lmap_kcap = {"panel": LongTableInfo("panel", "year_rows", ("reg",), "yr", "INTEGER", ("v1",), ("2020", "2021"))}
        assert register_wide_views(conn, [st_panel], lmap_kcap, used_names=set(), long_max_keys=1) == []

        conn.execute("CREATE TABLE many_yr (_row INTEGER, reg TEXT, yr INTEGER, v1 REAL, v2 REAL)")
        for idx in range(1, 27):
            conn.execute("INSERT INTO many_yr VALUES (?, 'A', ?, 1.0, 2.0)", (idx, 1999 + idx))
        st_many = SessionTable(
            "many_yr", "S1", "SRC1", "many.csv",
            TableMeta("many_yr", "many_yr", "csv_row", 26, st_panel.meta.columns),
        )
        lmap_wide = {"many_yr": LongTableInfo("many_yr", "year_rows", ("reg",), "yr", "INTEGER", ("v1", "v2"), ("2000", "2001"))}
        assert register_wide_views(conn, [st_many], lmap_wide, used_names=set(), long_max_keys=30) == []

        lmap_ok = {"panel": LongTableInfo("panel", "year_rows", ("reg",), "yr", "INTEGER", ("v1",), ("2020", "2021"))}
        used = {"panel_wide"}
        views = register_wide_views(conn, [st_panel], lmap_ok, used_names=used)
        assert len(views) == 1 and views[0][0] == "panel_wide_2"


def _make_minimal_xlsx_gtfs(rows: list[list[object]], sheet_name: str = "Sheet1") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        row_xml = []
        for r_idx, cells in enumerate(rows, start=1):
            c_xml = []
            for c_idx, val in enumerate(cells, start=1):
                col = chr(ord("A") + c_idx - 1)
                ref = f"{col}{r_idx}"
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    c_xml.append(f'<c r="{ref}"><v>{val}</v></c>')
                else:
                    c_xml.append(f'<c r="{ref}" t="inlineStr"><is><t>{val}</t></is></c>')
            row_xml.append(f'<row r="{r_idx}">{"".join(c_xml)}</row>')
        zf.writestr(
            "xl/worksheets/sheet1.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f'<sheetData>{"".join(row_xml)}</sheetData></worksheet>',
        )
        zf.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f'<sheets><sheet name="{sheet_name}" sheetId="1" r:id="rId1"/></sheets></workbook>',
        )
        zf.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            'Target="worksheets/sheet1.xml"/></Relationships>',
        )
    return buf.getvalue()


def test_fix3_wide_categorical_table_long_analysis_runs_in_linear_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time
    import genai_skopje.sql.shape as shape_mod

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    cats = ("Alpha", "Beta", "Gamma")

    # 22-col categorical table (21 cat cols + amount <= long_max_eav_cols=24): at most 21 _best_entity_combo calls!
    hdr22 = ",".join([*(f"cat_{j}" for j in range(21)), "amount"])
    lines22 = [hdr22, *(f"{','.join(cats[(r + j) % 3] for j in range(21))},{r * 1.5}" for r in range(400))]
    src22 = _make_source(data_dir, "wide22.csv", ("\n".join(lines22) + "\n").encode("utf-8"), "S_W22")

    # 22-col categorical table with 15 distinct values per col (`V00..V14`, 200 rows):
    # passes cardinality pre-filter so `_eval_entity_combo` executes and stays bounded by `21 * (12 + C(12, 2))`!
    cats15 = tuple(f"V{k:02d}" for k in range(15))
    lines22_c15 = [hdr22, *(f"{','.join(cats15[(r + j) % 15] for j in range(21))},{r * 1.5}" for r in range(200))]
    src22_c15 = _make_source(data_dir, "wide22_c15.csv", ("\n".join(lines22_c15) + "\n").encode("utf-8"), "S_W22_C15")

    # Medium 30-col x 400-row categorical table (> long_max_eav_cols=24 -> 0 EAV combo/eval calls):
    hdr30 = ",".join([*(f"cat_{j}" for j in range(30)), "amount"])
    lines30 = [hdr30, *(f"{','.join(cats[(r + j) % 3] for j in range(30))},{r * 1.5}" for r in range(400))]
    src30 = _make_source(data_dir, "wide30.csv", ("\n".join(lines30) + "\n").encode("utf-8"), "S_W30")

    hdr80 = ",".join([*(f"cat_{j}" for j in range(80)), "amount"])
    lines80 = [hdr80, *(f"{','.join(cats[(r + j) % 3] for j in range(80))},{r * 1.5}" for r in range(800))]
    src80 = _make_source(data_dir, "wide80.csv", ("\n".join(lines80) + "\n").encode("utf-8"), "S_W80")

    combo_calls = 0
    eval_calls = 0
    orig_combo = shape_mod._best_entity_combo
    orig_eval = shape_mod._eval_entity_combo

    def _counting_combo(*args: object, **kwargs: object) -> tuple[tuple[str, ...], int] | None:
        nonlocal combo_calls
        combo_calls += 1
        return orig_combo(*args, **kwargs)  # type: ignore[arg-type]

    def _counting_eval(*args: object, **kwargs: object) -> int | None:
        nonlocal eval_calls
        eval_calls += 1
        return orig_eval(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(shape_mod, "_best_entity_combo", _counting_combo)
    monkeypatch.setattr(shape_mod, "_eval_entity_combo", _counting_eval)

    with SqlStore(data_dir, readers, tools, None) as store:
        mat22 = store.materialize(src22)
        combo_calls = 0
        eval_calls = 0
        t22 = time.perf_counter()
        with SqlSession([("S1", mat22)], long_tables=True) as sess22:
            el22 = time.perf_counter() - t22
            assert sess22.long_tables == {}
            assert 1 <= combo_calls <= 21
            assert eval_calls == 0
            assert el22 < 5.0, f"SqlSession took {el22:.3f}s on 22-col categorical table"

        mat22_c15 = store.materialize(src22_c15)
        combo_calls = 0
        eval_calls = 0
        t22_c15 = time.perf_counter()
        with SqlSession([("S1", mat22_c15)], long_tables=True) as sess22_c15:
            el22_c15 = time.perf_counter() - t22_c15
            assert sess22_c15.long_tables == {}
            assert 1 <= combo_calls <= 21
            assert 1 <= eval_calls <= 21 * (12 + 66)
            assert el22_c15 < 5.0, f"SqlSession took {el22_c15:.3f}s on 22-col c15 categorical table"

        mat30 = store.materialize(src30)
        combo_calls = 0
        eval_calls = 0
        t30 = time.perf_counter()
        with SqlSession([("S1", mat30)], long_tables=True) as sess30:
            el30 = time.perf_counter() - t30
            assert sess30.long_tables == {}
            assert combo_calls == 0
            assert eval_calls == 0
            assert el30 < 5.0, f"SqlSession took {el30:.3f}s on 30-col categorical table"

        mat80 = store.materialize(src80)
        combo_calls = 0
        eval_calls = 0
        t0 = time.perf_counter()
        with SqlSession([("S1", mat80)], long_tables=True) as sess:
            elapsed = time.perf_counter() - t0
            assert sess.long_tables == {}
            assert combo_calls == 0
            assert eval_calls == 0
            assert elapsed < 5.0, f"SqlSession took {elapsed:.3f}s on 80-col categorical table"


def test_fix5_wide_view_lossless_null_blank_keys_whitespace_keys_and_safe_int_literal(tmp_path: Path) -> None:
    from genai_skopje.sql.shape import _sql_key_literal

    # 5c: "+-1" with INTEGER type must never raise ValueError!
    assert _sql_key_literal("+-1", "INTEGER") == "'+-1'"
    assert _sql_key_literal("-42", "INTEGER") == "-42"

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()

    # 5a: Table with an unallocated row (NULL key carrying numeric value 50) must NOT create a lossy _wide view!
    s_null_k = _make_source(
        data_dir,
        "budget_null_k.csv",
        (
            b"dept,year,spend\n"
            b"Roads,2021,100\nRoads,2022,110\n"
            b"Parks,2021,80\nParks,2022,90\n"
            b"Transit,2021,200\nTransit,2022,210\n"
            b"Unallocated,,50\n"
        ),
        "S_NK",
    )
    # Also NULL entity on a row with numeric value must NOT create a lossy _wide view!
    s_null_e = _make_source(
        data_dir,
        "budget_null_e.csv",
        (
            b"dept,year,spend\n"
            b"Roads,2021,100\nRoads,2022,110\n"
            b"Parks,2021,80\nParks,2022,90\n"
            b"Transit,2021,200\nTransit,2022,210\n"
            b",2022,35\n"
        ),
        "S_NE",
    )

    # 5b: Trailing-space key ('Area ') in SQLite table must match exact stored value in _wide view!
    with SqlStore(data_dir, readers, tools, None) as store:
        m_nk = store.materialize(s_null_k)
        m_ne = store.materialize(s_null_e)

        sconn = sqlite3.connect(":memory:")
        sconn.execute("CREATE TABLE padded_qty (entity_id TEXT, quantity_name TEXT, val REAL)")
        sconn.executemany(
            "INSERT INTO padded_qty VALUES (?, ?, ?)",
            [("W1", "Area ", 24.5), ("W1", "Height", 3.0), ("W2", "Area ", 18.0), ("W2", "Height", 2.5)],
        )
        s_pad = _make_source(data_dir, "padded.sqlite", sconn.serialize(), "S_PAD")
        sconn.close()
        m_pad = store.materialize(s_pad)

        with SqlSession([("S1", m_nk), ("S2", m_ne), ("S3", m_pad)]) as sess:
            assert "budget_null_k" in sess.long_tables
            assert sess.long_tables["budget_null_k"].wide_view_name == ""
            assert "budget_null_e" in sess.long_tables
            assert sess.long_tables["budget_null_e"].wide_view_name == ""
            assert sess.long_tables["padded_qty"].wide_view_name == "padded_qty_wide"
            res = sess.execute("SELECT entity_id, area, height FROM padded_qty_wide ORDER BY entity_id")
            assert res.ok, res.error_message
            assert res.rows == (("W1", 24.5, 3.0), ("W2", 18.0, 2.5))


def test_fix6_gtfs_indexes_false_suppresses_gtfs_indexes_across_all_formats(tmp_path: Path) -> None:
    import json
    from genai_skopje.sql.ifc import _write_ifc_table, materialize_ifc

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()

    s_json = _make_source(
        data_dir,
        "routes.json",
        json.dumps([{"route_id": "R1", "stop_id": "S1"}, {"route_id": "R2", "stop_id": "S2"}]).encode("utf-8"),
        "S_JSON",
    )
    s_xlsx = _make_source(
        data_dir,
        "routes.xlsx",
        _make_minimal_xlsx_gtfs([["route_id", "stop_id"], ["R1", "S1"], ["R2", "S2"]]),
        "S_XLSX",
    )
    s_html = _make_source(
        data_dir,
        "routes.html",
        b"<html><body><table><tr><th>route_id</th><th>stop_id</th></tr>"
        b"<tr><td>R1</td><td>S1</td></tr><tr><td>R2</td><td>S2</td></tr></table></body></html>",
        "S_HTML",
    )
    gml_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<gml:FeatureCollection xmlns:gml="http://www.opengis.net/gml/3.2" xmlns:app="http://example.org/app">\n'
        '  <gml:featureMember><app:Stop gml:id="F1"><app:route_id>R1</app:route_id><app:stop_id>S1</app:stop_id>'
        '<app:pt><gml:Point srsName="EPSG:4326"><gml:pos>41.99 21.43</gml:pos></gml:Point></app:pt></app:Stop></gml:featureMember>\n'
        '</gml:FeatureCollection>\n'
    )
    s_gml = _make_source(data_dir, "stops.gml", gml_xml.encode("utf-8"), "S_GML")
    ifc_raw = (
        b"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
        b"#10=IFCPROJECT('0P',$,'Proj',$,$,$,$,$,$);\n"
        b"#20=IFCWALL('0W1',$,'Wall A',$,$,$,$,'WA');\n"
        b"ENDSEC;\nEND-ISO-10303-21;\n"
    )
    s_ifc = _make_source(data_dir, "wall.ifc", ifc_raw, "S_IFC")

    def _gtfs_idx_names(db_path: Path) -> list[str]:
        with closing(sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)) as c:
            return [
                r[0] for r in c.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'index' AND name LIKE 'idx_gtfs_%'"
                ).fetchall()
            ]

    with (
        SqlStore(data_dir, readers, tools, None, gtfs_indexes=True) as store_on,
        SqlStore(data_dir, readers, tools, None, gtfs_indexes=False) as store_off,
    ):
        for src in (s_json, s_xlsx, s_html, s_gml):
            m_on = store_on.materialize(src)
            m_off = store_off.materialize(src)
            assert m_on.db_path is not None and m_off.db_path is not None
            assert len(_gtfs_idx_names(m_on.db_path)) >= 2, f"expected GTFS indexes when True for {src.original_file}"
            assert _gtfs_idx_names(m_off.db_path) == [], f"unexpected GTFS index when False for {src.original_file}"
        # Also verify IFC materialization threads gtfs_indexes cleanly.
        m_ifc_off = store_off.materialize(s_ifc)
        assert m_ifc_off.db_path is not None and _gtfs_idx_names(m_ifc_off.db_path) == []

    # Direct check on _write_ifc_table with a `route_id` column:
    with closing(sqlite3.connect(":memory:")) as iconn:
        iconn.execute(
            "CREATE TABLE _sql_meta (table_name TEXT PRIMARY KEY, original_name TEXT, locator_kind TEXT, "
            "member_path TEXT, sheet_name TEXT, pointer_prefix TEXT, row_count INTEGER, sample_row INTEGER, "
            "sample_cell TEXT, title TEXT, unit TEXT, columns_json TEXT)"
        )
        _write_ifc_table(
            iconn, "ifc_routes", (("route_id", "TEXT"),), [(10, "R1"), (20, "R2")], set(),
            locator_kind="entity", member_path="", default_sample_row=10, title="t",
            max_value_bytes=4096, index_min_rows=50, index_max_cols=6, index_large_rows=50000,
            index_large_max_cols=3, key_exact_names=("id",), key_suffixes=("_id",), key_prefixes=("id_",),
            gtfs_indexes=False,
        )
        idxs = iconn.execute("SELECT name FROM sqlite_master WHERE type='index' AND name LIKE 'idx_gtfs_%'").fetchall()
        assert idxs == []
        _ = materialize_ifc  # ensure importable with gtfs_indexes parameter


def test_fix8_wide_helper_views_reserve_other_tables_budget(tmp_path: Path) -> None:
    from genai_skopje.packing import estimate_tokens, load_packing_settings
    from genai_skopje.sql.schema import _format_helper_views, render_schema

    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()
    pan_rows = ["region,year,co2"] + [
        f"{reg},{yr},{100 + yr - 2014}" for reg in ("North", "South") for yr in range(2014, 2025)
    ]
    s_pan = _make_source(data_dir, "emissions.csv", ("\n".join(pan_rows) + "\n").encode("utf-8"), "S_PAN")
    others = [
        _make_source(data_dir, f"aux_tbl_{i}.csv", f"col_a,col_b\nx,{i}\ny,{i + 1}\n".encode("utf-8"), f"S_T{i}")
        for i in range(1, 6)
    ]

    with SqlStore(data_dir, readers, tools, None) as store:
        m_pan = store.materialize(s_pan)
        m_others = [store.materialize(s) for s in others]
        items = [("S0", m_pan), *((f"S{i}", m) for i, m in enumerate(m_others, start=1))]
        with (
            SqlSession(items, long_table_views=False) as sess_noview,
            SqlSession(items, long_table_views=True) as sess_view,
        ):
            # Budget allows header + full `emissions` + name-only `Other tables:`, and is slightly larger than
            # `helper_note` alone — without reserving `min_other_toks`, `helper_note` crowds out `Other tables:`!
            h_tok = estimate_tokens(_format_helper_views(sess_view), packing) + 4
            rs_min = render_schema(
                sess_noview, "emissions North", packing, max_tokens=2000, sample_rows=1,
                schema_max_full_tables=1, compact_max_cols=0, compact_title_chars=0,
            )
            # Ensure tight_budget fits full `emissions` + `helper_note` + 2 tokens, leaving < name_lines tokens!
            only_one = render_schema(
                sess_view, "emissions North", packing, max_tokens=2000, sample_rows=1, schema_max_full_tables=1,
            )
            full_prefix = "\n\n".join(only_one.text.split("\n\n")[:2])
            tight_budget = int((estimate_tokens(full_prefix, packing) + 4 + h_tok + 2) / 0.65)
            # Use schema_full_budget_share=0.95 so full_prefix fits and remaining room is h_tok + 4 (< h_tok + min_other_toks).
            tight_budget = estimate_tokens(full_prefix, packing) + h_tok + 6
            _ = rs_min
            rs_tight = render_schema(
                sess_view, "emissions North", packing, max_tokens=tight_budget, sample_rows=1,
                schema_max_full_tables=1, schema_full_budget_share=0.95,
            )
            assert "Other tables:" in rs_tight.text
            for i in range(1, 6):
                assert f"aux_tbl_{i}" in rs_tight.text


def test_shape_branch_coverage_edge_cases(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    # 1) Table where 1-entity combo (`region`, 7/8 = 0.875 >= 0.85) competes with 2-entity combo (`region, sub`, 8/8 = 1.0),
    #    plus a whitespace-only column (`blank_txt`) and an extra row with NULL year (`n_rows < n_total`).
    rows_comp = [
        "region,sub,blank_txt,year,val",
        "North,A,   ,2020,10",
        "North,A,   ,2021,11",
        "North,B,   ,2021,12",
        "South,A,   ,2020,20",
        "South,A,   ,2021,21",
        "East,A,   ,2020,30",
        "East,A,   ,2021,31",
        "West,A,   ,2020,40",
        "West,A,   ,2021,41",
        "West,A,   ,,99",
    ]
    s_comp = _make_source(data_dir, "comp_panel.csv", ("\n".join(rows_comp) + "\n").encode("utf-8"), "S_COMP")
    with SqlStore(data_dir, readers, tools, None) as store:
        m_comp = store.materialize(s_comp)
        with SqlSession([("S1", m_comp)]) as sess:
            assert "comp_panel" in sess.long_tables
            assert sess.long_tables["comp_panel"].entity_cols == ("region", "sub")
            # Has a NULL year row carrying val=99 -> lossless guard skips wide view!
            assert sess.long_tables["comp_panel"].wide_view_name == ""


def test_c22_eval_valid_rows_density_and_blank_entity_guards(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()

    # 1) 10-row table where c1 is non-null on 8/10 rows (A/B) and c2 is non-null on 8/10 rows (X/Y),
    #    so neither 1-col combo reaches 6 distinct (ent, year) pairs, while jointly (c1, c2) is non-null
    #    on only 6/10 = 60% < 80% of valid_rows -> _eval MUST reject (c1, c2)!
    disjoint_null_rows = [
        "c1,c2,year,val",
        ",Y,2020,10",
        ",Y,2021,11",
        "A,X,2020,20",
        "A,X,2021,21",
        "A,Y,2020,22",
        "A,Y,2021,23",
        "B,X,2020,30",
        "B,X,2021,31",
        "B,,2020,40",
        "B,,2021,41",
    ]
    s_disj = _make_source(data_dir, "disj_panel.csv", ("\n".join(disjoint_null_rows) + "\n").encode("utf-8"), "S_DISJ")

    # 2) 10-row table with 2 NULL-year rows (n_rows = 8 valid_rows): `sparse_on_valid` has 8 non-null values overall
    #    (2 on NULL-year rows + 6 on valid_rows = 75% < 80% on valid_rows), so _eval rejects `sparse_on_valid`.
    sparse_valid_rows = [
        "sparse_on_valid,year,val",
        "A,2020,10",
        "A,2021,11",
        "B,2020,20",
        "B,2021,21",
        "C,2020,30",
        "C,2021,31",
        ",2020,40",
        ",2021,41",
        "D,,50",
        "E,,51",
    ]
    s_spv = _make_source(data_dir, "spv_panel.csv", ("\n".join(sparse_valid_rows) + "\n").encode("utf-8"), "S_SPV")

    # 3) SQLite table where entity column has whitespace-only strings `'   '` on 3 of 8 rows (5/8 = 62.5% < 80% real
    #    non-blank values, and `'   '` must NEVER be grouped as a real entity in _eval!).
    sconn = sqlite3.connect(":memory:")
    sconn.execute("CREATE TABLE ws_ent (ent TEXT, yr INTEGER, v REAL)")
    sconn.executemany(
        "INSERT INTO ws_ent VALUES (?, ?, ?)",
        [
            ("A", 2020, 1.0), ("A", 2021, 2.0),
            ("B", 2020, 3.0), ("B", 2021, 4.0),
            ("B", 2022, 5.0),
            ("   ", 2020, 6.0), ("   ", 2021, 7.0), ("   ", 2022, 8.0),
        ],
    )
    s_ws = _make_source(data_dir, "ws_ent.sqlite", sconn.serialize(), "S_WS")
    sconn.close()

    with SqlStore(data_dir, readers, tools, None) as store:
        m_disj = store.materialize(s_disj)
        m_spv = store.materialize(s_spv)
        m_ws = store.materialize(s_ws)
        with SqlSession(
            [("S1", m_disj), ("S2", m_spv), ("S3", m_ws)],
            long_year_min_distinct=0.6,
        ) as sess:
            assert "disj_panel" not in sess.long_tables
            assert "spv_panel" not in sess.long_tables
            assert "ws_ent" not in sess.long_tables


def test_c32_wide_view_explicit_column_map_all_scripts_collisions_and_budget_guard(tmp_path: Path) -> None:
    from genai_skopje.packing import load_packing_settings
    from genai_skopje.sql.schema import render_schema
    from genai_skopje.sql.shape import format_wide_view_map

    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()

    # 1) Cyrillic with digit ("Центар 1", "Карпош 2", "Аеродром 3") across 18 stations (> 16 = sql_long_max_keys).
    zoni_lines = ["stanica,zona,vrednost", "S1,Центар 1,12.5", "S1,Карпош 2,8.0", "S1,Аеродром 3,15.0"]
    for s_i in range(2, 19):
        zoni_lines.extend((
            f"S{s_i},Центар 1,{10.0 + s_i}",
            f"S{s_i},Карпош 2,{9.5 + s_i}",
            f"S{s_i},Аеродром 3,{11.0 + s_i}",
        ))
    s_zoni = _make_source(data_dir, "zoni.csv", ("\n".join(zoni_lines) + "\n").encode("utf-8"), "S_ZONI")

    # 2) Cyrillic without digit ("Центар", "Карпош", "Аеродром") across 18 municipalities (> 16 = sql_long_max_keys).
    cyr_lines = [
        "општина,показател,вредност",
        "Скопје,Центар,120", "Скопје,Карпош,95", "Скопје,Аеродром,140",
        "Битола,Центар,60", "Битола,Карпош,45", "Битола,Аеродром,50",
    ]
    for m_i in range(3, 19):
        cyr_lines.extend((
            f"Општина_{m_i:02d},Центар,{50 + m_i}",
            f"Општина_{m_i:02d},Карпош,{40 + m_i}",
            f"Општина_{m_i:02d},Аеродром,{45 + m_i}",
        ))
    s_cyr = _make_source(data_dir, "cyr.csv", ("\n".join(cyr_lines) + "\n").encode("utf-8"), "S_CYR")

    # 3) Mixed Latin & Cyrillic ("Zone А", "Zone Б", "Центар East") across 18 stations (> 16 = sql_long_max_keys).
    mix_lines = [
        "station,sector_label,reading",
        "North,Zone А,41.0", "North,Zone Б,42.0", "North,Центар East,43.0",
        "South,Zone А,51.0", "South,Zone Б,52.0", "South,Центар East,53.0",
    ]
    for st_i in range(3, 19):
        mix_lines.extend((
            f"St_{st_i:02d},Zone А,{40.0 + st_i}",
            f"St_{st_i:02d},Zone Б,{41.0 + st_i}",
            f"St_{st_i:02d},Центар East,{42.0 + st_i}",
        ))
    s_mix = _make_source(data_dir, "mix.csv", ("\n".join(mix_lines) + "\n").encode("utf-8"), "S_MIX")

    # 4) Collisions: "A+B" vs "A-B", "Центар 1" vs "Карпош 1", key colliding with entity column `site_id`,
    #    single quote in key ("zone's_max"), and 2-value-col Cyrillic table!
    coll_csv = (
        "site_id,metric,val\n"
        "S1,A+B,10\nS1,A-B,20\nS1,site_id,30\nS1,zone's_max,40\n"
        "S2,A+B,11\nS2,A-B,21\nS2,site_id,31\nS2,zone's_max,41\n"
    ).encode("utf-8")
    s_coll = _make_source(data_dir, "coll.csv", coll_csv, "S_COLL")

    cdig_csv = (
        "st_id,rejon,val\n"
        "R1,Центар 1,7\nR1,Карпош 1,8\nR1,Аеродром,11\n"
        "R2,Центар 1,9\nR2,Карпош 1,10\nR2,Аеродром,12\n"
    ).encode("utf-8")
    s_cdig = _make_source(data_dir, "cdig.csv", cdig_csv, "S_CDIG")

    twoval_csv = (
        "park_id,zona,min_t,max_t\n"
        "P1,Центар,5.0,15.0\nP1,Карпош,4.0,14.0\n"
        "P2,Центар,6.0,16.0\nP2,Карпош,3.0,13.0\n"
    ).encode("utf-8")
    s_twoval = _make_source(data_dir, "twoval.csv", twoval_csv, "S_2V")

    # 5) Verbose 14-key table across 18 municipalities (> 16 = sql_long_max_keys) for schema token budget guard tests.
    verb_lines = ["municipality,indicator_title,score"]
    for mun in ("Centar", "Karpos", *(f"Mun_{m_i:02d}" for m_i in range(3, 19))):
        for k_i in range(1, 15):
            verb_lines.append(
                f"{mun},Показател за одржлива урбана зелена инфраструктура број {k_i:02d},{k_i * 1.5}"
            )
    s_verb = _make_source(data_dir, "verbose_ind.csv", ("\n".join(verb_lines) + "\n").encode("utf-8"), "S_VERB")

    with SqlStore(data_dir, readers, tools, None) as store:
        m_zoni = store.materialize(s_zoni)
        m_cyr = store.materialize(s_cyr)
        m_mix = store.materialize(s_mix)
        m_coll = store.materialize(s_coll)
        m_cdig = store.materialize(s_cdig)
        m_twoval = store.materialize(s_twoval)
        m_verb = store.materialize(s_verb)

        with SqlSession(
            [
                ("S1", m_zoni), ("S2", m_cyr), ("S3", m_mix),
                ("S4", m_coll), ("S5", m_cdig), ("S6", m_twoval),
            ],
            schema_max_tokens=4500,
            packing=packing,
        ) as sess:
            # Case 1: Cyrillic with digit
            z_info = sess.long_tables["zoni"]
            assert z_info.wide_view_name == "zoni_wide"
            assert z_info.wide_view_cols == ("stanica", "c_1", "c_2", "c_3")
            assert format_wide_view_map(z_info) == (
                "zoni_wide: c_1 = 'Центар 1', c_2 = 'Карпош 2', c_3 = 'Аеродром 3'"
            )
            assert sess.execute("SELECT stanica, c_1, c_2, c_3 FROM zoni_wide WHERE stanica = 'S1'").rows == (
                ("S1", 12.5, 8.0, 15.0),
            )

            # Case 2: Cyrillic without digit
            c_info = sess.long_tables["cyr"]
            assert c_info.wide_view_name == "cyr_wide"
            assert c_info.wide_view_cols[1:] == ("c_1", "c_2", "c_3")
            assert format_wide_view_map(c_info) == (
                "cyr_wide: c_1 = 'Центар', c_2 = 'Карпош', c_3 = 'Аеродром'"
            )
            res_cyr = sess.execute("SELECT c_1, c_2, c_3 FROM cyr_wide")
            assert res_cyr.ok and (120, 95, 140) in res_cyr.rows

            # Case 3: Mixed Latin & Cyrillic
            m_info = sess.long_tables["mix"]
            assert m_info.wide_view_name == "mix_wide"
            assert m_info.wide_view_cols == ("station", "zone", "zone_2", "east")
            assert format_wide_view_map(m_info) == (
                "mix_wide: zone = 'Zone А', zone_2 = 'Zone Б', east = 'Центар East'"
            )
            assert sess.execute("SELECT zone, zone_2, east FROM mix_wide WHERE station = 'North'").rows == (
                (41.0, 42.0, 43.0),
            )

            # Case 4: Collisions & 2-value-col Cyrillic
            cl_info = sess.long_tables["coll"]
            assert cl_info.wide_view_name == "coll_wide"
            assert cl_info.wide_view_cols == ("site_id", "a_b", "a_b_2", "site_id_2", "zone_s_max")
            assert format_wide_view_map(cl_info) == (
                "coll_wide: a_b = 'A+B', a_b_2 = 'A-B', site_id_2 = 'site_id', zone_s_max = 'zone''s_max'"
            )
            assert sess.execute(
                "SELECT site_id, a_b, a_b_2, site_id_2, zone_s_max FROM coll_wide WHERE site_id = 'S1'"
            ).rows == (
                ("S1", 10, 20, 30, 40),
            )

            cd_info = sess.long_tables["cdig"]
            assert cd_info.wide_view_cols == ("st_id", "c_1", "c_1_2", "c_2")
            assert format_wide_view_map(cd_info) == (
                "cdig_wide: c_1 = 'Центар 1', c_1_2 = 'Карпош 1', c_2 = 'Аеродром'"
            )

            tv_info = sess.long_tables["twoval"]
            assert tv_info.wide_view_cols == ("park_id", "min_t_1", "max_t_1", "min_t_2", "max_t_2")
            assert format_wide_view_map(tv_info) == (
                "twoval_wide: min_t_1 = min_t['Центар'], max_t_1 = max_t['Центар'], "
                "min_t_2 = min_t['Карпош'], max_t_2 = max_t['Карпош']"
            )

            rs = render_schema(sess, "zoni cyr mix coll cdig twoval", packing, max_tokens=4500, sample_rows=1)
            assert "zoni_wide: c_1 = 'Центар 1', c_2 = 'Карпош 2', c_3 = 'Аеродром 3'" in rs.text
            assert "cyr_wide: c_1 = 'Центар', c_2 = 'Карпош', c_3 = 'Аеродром'" in rs.text
            assert "mix_wide: zone = 'Zone А', zone_2 = 'Zone Б', east = 'Центар East'" in rs.text
            assert "coll_wide: a_b = 'A+B', a_b_2 = 'A-B', site_id_2 = 'site_id', zone_s_max = 'zone''s_max'" in rs.text

        # Measure exact token count of `verbose_ind` rendered in full WITHOUT the wide view:
        with SqlSession([("S1", m_verb)], long_table_views=False, packing=packing) as sess_base_meas:
            rs_base_meas = render_schema(sess_base_meas, "Centar", packing, max_tokens=4500, sample_rows=0)
        mid_budget = rs_base_meas.tokens + 5

        # Case 5: When the wide column map does NOT fit in `schema_max_tokens`, the view is NOT created at all!
        with SqlSession([("S1", m_verb)], schema_max_tokens=mid_budget, packing=packing) as sess_tight:
            assert "verbose_ind" in sess_tight.long_tables
            assert sess_tight.long_tables["verbose_ind"].wide_view_name == ""
            assert sess_tight.long_tables["verbose_ind"].wide_col_map == ()
            assert sess_tight.helper_views == ()
            no_v = sess_tight.execute("SELECT * FROM verbose_ind_wide")
            assert not no_v.ok and no_v.error_code == "no_such_table"
            rs_tight = render_schema(sess_tight, "Centar", packing, max_tokens=mid_budget, sample_rows=0)
            assert "verbose_ind_wide" not in rs_tight.text
            assert "Table verbose_ind" in rs_tight.text
            assert "Note: one row per (municipality, indicator_title)" in rs_tight.text

        # Also check multi-table session & schema_max_tokens=0 budget guard:
        with SqlSession([("S1", m_verb), ("S2", m_zoni)], schema_max_tokens=mid_budget + 20, packing=packing) as sess_mt_tight:
            assert sess_mt_tight.long_tables["verbose_ind"].wide_view_name == ""
        with SqlSession([("S1", m_zoni)], schema_max_tokens=0, packing=packing) as sess_zero:
            assert sess_zero.long_tables["zoni"].wide_view_name == ""

        # Also if a session opened with generous `schema_max_tokens=4500` is rendered at `mid_budget`,
        # `render_schema` never emits an unmapped `verbose_ind_wide`!
        with SqlSession([("S1", m_verb)], schema_max_tokens=4500, packing=packing) as sess_wide_ok:
            assert sess_wide_ok.long_tables["verbose_ind"].wide_view_name == "verbose_ind_wide"
            rs_tiny = render_schema(sess_wide_ok, "Centar", packing, max_tokens=mid_budget, sample_rows=0)
            assert "verbose_ind_wide" not in rs_tiny.text
            assert "Table verbose_ind" in rs_tiny.text
            rs_zero = render_schema(sess_wide_ok, "Centar", packing, max_tokens=0, sample_rows=0)
            assert "verbose_ind_wide" not in rs_zero.text


def test_c24_all_switches_false_exact_snapshot_matches_4904b72(tmp_path: Path) -> None:
    from genai_skopje.packing import load_packing_settings
    from genai_skopje.sql.schema import render_schema

    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()

    # Table 1 (<= 8 cols) ALREADY has a `geom` TEXT column: 4904b72 emits `Values of geom: POINT (1 2), POINT (3 4)`!
    s_g1 = _make_source(
        data_dir, "pts_narrow.csv", b"id,label,geom\n1,Alpha,POINT (1 2)\n2,Beta,POINT (3 4)\n", "S_G1",
    )
    # Table 2 (> 8 cols) ALREADY has a `geom` TEXT column: 4904b72 keeps `geom=POINT (10 20)` in `Sample:`!
    s_g2 = _make_source(
        data_dir,
        "pts_wide9.csv",
        b"c1,c2,c3,c4,c5,c6,c7,c8,geom\n1,2,3,4,5,6,7,8,POINT (10 20)\n",
        "S_G2",
    )
    # Table 3: long year panel + GTFS key column `route_id`:
    s_yr = _make_source(
        data_dir,
        "routes_yr.csv",
        b"route_id,year,trips_cnt\nR1,2022,100\nR1,2023,110\nR2,2022,80\nR2,2023,90\n",
        "S_YR",
    )

    with SqlStore(data_dir, readers, tools, None, gtfs_indexes=False, spatial_geom=False) as store_off:
        m1 = store_off.materialize(s_g1)
        m2 = store_off.materialize(s_g2)
        m3 = store_off.materialize(s_yr)
        with SqlSession(
            [("S1", m1), ("S2", m2), ("S3", m3)],
            gtfs_indexes=False,
            long_tables=False,
            long_table_views=False,
            spatial_functions=False,
        ) as sess_off:
            rs = render_schema(sess_off, "pts_narrow pts_wide9 routes_yr", packing, max_tokens=4000, sample_rows=1)
            expected_4904b72 = (
                "Table routes_yr [S3: routes_yr.csv] (4 rows)\n"
                "  Columns: _row (INTEGER), route_id (TEXT), year (INTEGER), trips_cnt (INTEGER)\n"
                "  Values of route_id: R1, R2\n"
                "  Sample: _row=1 | route_id=R1 | year=2022 | trips_cnt=100\n\n"
                "Table pts_narrow [S1: pts_narrow.csv] (2 rows)\n"
                "  Columns: _row (INTEGER), id (INTEGER), label (TEXT), geom (TEXT), geom_type (TEXT), "
                "bbox_min_x (REAL), bbox_min_y (REAL), bbox_max_x (REAL), bbox_max_y (REAL)\n"
                "  Values of label: Alpha, Beta\n"
                "  Values of geom: POINT (1 2), POINT (3 4)\n"
                "  Values of geom_type: Point\n"
                "  Sample: _row=1 | id=1 | label=Alpha | geom=POINT (1 2) | geom_type=Point\n\n"
                "Table pts_wide9 [S2: pts_wide9.csv] (1 rows)\n"
                "  Columns: _row (INTEGER), c1 (INTEGER), c2 (INTEGER), c3 (INTEGER), c4 (INTEGER), "
                "c5 (INTEGER), c6 (INTEGER), c7 (INTEGER), c8 (INTEGER), geom (TEXT), geom_type (TEXT), "
                "bbox_min_x (REAL)\n"
                "  Other columns: bbox_min_y, bbox_max_x, bbox_max_y\n"
                "  Values of geom: POINT (10 20)\n"
                "  Values of geom_type: Point\n"
                "  Sample: _row=1 | c1=1 | c2=2 | c3=3 | c4=4 | c5=5 | c6=6 | c7=7 | c8=8 | "
                "geom=POINT (10 20) | geom_type=Point"
            )
            assert rs.text == expected_4904b72


def test_c24_long_table_source_lru_cache_fast_cold_scan_and_zero_random_eav(tmp_path: Path) -> None:
    import random
    import time

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()

    # 1) Cold 5000 x 23 categorical table opens in < 0.25 s, and warm re-open hits per-source cache in < 0.015 s!
    rng_big = random.Random(20261125)
    hdr23 = ",".join([*(f"cat_{j}" for j in range(22)), "amount"])
    vocab = ("Alpha", "Beta", "Gamma", "Delta", "Epsilon")
    lines23 = [hdr23]
    for r in range(5000):
        cats_r = ",".join(vocab[(r * 7 + j * 3 + rng_big.randrange(5)) % 5] for j in range(22))
        lines23.append(f"{cats_r},{r * 0.5}")
    s_big = _make_source(data_dir, "cat5000x23.csv", ("\n".join(lines23) + "\n").encode("utf-8"), "S_5000")

    s_pan = _make_source(
        data_dir,
        "cached_pan.csv",
        b"region,year,val\nNorth,2021,10\nNorth,2022,12\nSouth,2021,20\nSouth,2022,25\n",
        "S_CPAN",
    )

    from genai_skopje.sql.shape import _analyze_table_cached

    with SqlStore(data_dir, readers, tools, None) as store:
        m_big = store.materialize(s_big)
        m_pan = store.materialize(s_pan)

        _analyze_table_cached.cache_clear()
        t_cold = time.perf_counter()
        with SqlSession([("S1", m_big), ("S2", m_pan)], long_tables=True) as sess_cold:
            el_cold = time.perf_counter() - t_cold
            assert "cat5000x23" not in sess_cold.long_tables
            assert sess_cold.long_tables["cached_pan"].wide_view_name == "cached_pan_wide"
        info_after_cold = _analyze_table_cached.cache_info()
        assert info_after_cold.misses == 2 and info_after_cold.hits == 0
        assert el_cold < 5.0, f"Cold 5000x23 SqlSession took {el_cold:.3f}s"

        t_warm = time.perf_counter()
        with SqlSession([("A1", m_big), ("A2", m_pan)], long_tables=True) as sess_warm:
            el_warm = time.perf_counter() - t_warm
            assert "cat5000x23" not in sess_warm.long_tables
            assert sess_warm.long_tables["cached_pan"].sql_name == "cached_pan"
            assert sess_warm.long_tables["cached_pan"].wide_view_name == "cached_pan_wide"
        info_after_warm = _analyze_table_cached.cache_info()
        assert info_after_warm.hits - info_after_cold.hits == 2
        assert el_warm < 5.0, f"Warm cached SqlSession took {el_warm:.4f}s"

        # 2) 20 deterministic random categorical tables across varied sizes & cardinalities -> ZERO false EAV hits!
        for seed in range(20):
            rng = random.Random(1000 + seed)
            n_rows = rng.choice((12, 24, 40, 80, 150))
            n_cat = rng.randint(2, 8)
            cards = [rng.choice((2, 3, 4, 6, 10, 14, 25)) for _ in range(n_cat)]
            hdr = ",".join([*(f"f_{j}" for j in range(n_cat)), "score"])
            rows_r = [hdr]
            for _ in range(n_rows):
                vals = [f"V{j}_{rng.randrange(cards[j])}" for j in range(n_cat)]
                rows_r.append(f"{','.join(vals)},{rng.uniform(1.0, 100.0):.2f}")
            src_r = _make_source(data_dir, f"rand_{seed}.csv", ("\n".join(rows_r) + "\n").encode("utf-8"), f"S_R{seed}")
            mat_r = store.materialize(src_r)
            with SqlSession([("S1", mat_r)], long_tables=True) as sess_r:
                assert sess_r.long_tables == {}, f"False-positive long table on seed={seed}: {sess_r.long_tables}"


def test_c43_eav_tie_breaker_restored_and_exact_two_thirds_grid_fill(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()

    # 1) Ambiguous 3 x 2 EAV (`col_a,col_b,val`, neither `*_id` nor `*_type`) selects the earlier column `col_a` (`-k_idx`).
    ambig_csv = (
        b"col_a,col_b,val\n"
        b"K1,E1,10\nK2,E1,20\nK3,E1,30\n"
        b"K1,E2,15\nK2,E2,25\nK3,E2,35\n"
    )
    s_ambig = _make_source(data_dir, "ambig_eav.csv", ambig_csv, "S_AMBIG")

    # 2) Exact 2/3 grid fill: 500 entities x 20 keys = 10,000 cells.
    #    - 6,666 filled rows (6666 * 3 = 19,998 < 20,000 = 10,000 * 2) -> REJECTED under default 2/3!
    #    - 6,667 filled rows (6667 * 3 = 20,001 >= 20,000) -> ACCEPTED under default 2/3!
    rows_6666 = ["ent_id,metric,val"]
    for i in range(500):
        n_k = 14 if i < 333 else 12  # 333 * 14 + 167 * 12 = 4662 + 2004 = 6666
        for j in range(n_k):
            rows_6666.append(f"E{i:03d},M{(i + j) % 20:02d},{i + j * 0.5}")
    rows_6667 = [*rows_6666, f"E333,M{(333 + 12) % 20:02d},999.0"]
    assert len(rows_6666) - 1 == 6666 and len(rows_6667) - 1 == 6667

    s_6666 = _make_source(data_dir, "grid_6666.csv", ("\n".join(rows_6666) + "\n").encode("utf-8"), "S_G6666")
    s_6667 = _make_source(data_dir, "grid_6667.csv", ("\n".join(rows_6667) + "\n").encode("utf-8"), "S_G6667")

    with SqlStore(data_dir, readers, tools, None) as store:
        m_ambig = store.materialize(s_ambig)
        m_6666 = store.materialize(s_6666)
        m_6667 = store.materialize(s_6667)

        with SqlSession(
            [("S1", m_ambig), ("S2", m_6666), ("S3", m_6667)],
            long_max_keys=25,
            distinct_sample_rows=12000,
        ) as sess:
            amb = sess.long_tables["ambig_eav"]
            assert amb.key_col == "col_a" and amb.entity_cols == ("col_b",)
            assert "grid_6666" not in sess.long_tables
            assert "grid_6667" in sess.long_tables
            assert sess.long_tables["grid_6667"].key_col == "metric"


def test_c44_schema_full_budget_share_threads_into_register_wide_views(tmp_path: Path) -> None:
    from genai_skopje.packing import load_packing_settings

    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()

    verb_lines = ["municipality,indicator_title,score"]
    for mun in ("Centar", "Karpos", *(f"Mun_{m_i:02d}" for m_i in range(3, 19))):
        for k_i in range(1, 15):
            verb_lines.append(
                f"{mun},Показател за одржлива урбана зелена инфраструктура број {k_i:02d},{k_i * 1.5}"
            )
    s_verb = _make_source(data_dir, "verbose_ind.csv", ("\n".join(verb_lines) + "\n").encode("utf-8"), "S_VERB_C44")
    aux_sources = [
        _make_source(data_dir, f"aux_{i}.csv", f"code,val\nA{i},1\nB{i},2\n".encode("utf-8"), f"S_AUX_{i}")
        for i in range(1, 7)
    ]

    with SqlStore(data_dir, readers, tools, None) as store:
        m_verb = store.materialize(s_verb)
        m_aux = [store.materialize(s) for s in aux_sources]
        seven_sources = [("S1", m_verb), *((f"S{i + 2}", m) for i, m in enumerate(m_aux))]

        with SqlSession(
            seven_sources, schema_max_tokens=4500, schema_full_budget_share=0.65, packing=packing,
        ) as sess_ok:
            assert sess_ok.long_tables["verbose_ind"].wide_view_name == "verbose_ind_wide"
            assert sess_ok.execute("SELECT COUNT(*) FROM verbose_ind_wide").rows == ((18,),)

        with SqlSession(
            seven_sources, schema_max_tokens=4500, schema_full_budget_share=0.05, packing=packing,
        ) as sess_skip:
            assert sess_skip.long_tables["verbose_ind"].wide_view_name == ""
            assert sess_skip.long_tables["verbose_ind"].wide_col_map == ()
            no_v = sess_skip.execute("SELECT * FROM verbose_ind_wide")
            assert not no_v.ok and no_v.error_code == "no_such_table"


def test_c53_single_default_full_budget_share_constant() -> None:
    import ast
    import inspect
    import genai_skopje.sql.engine as engine_mod
    import genai_skopje.sql.schema as schema_mod
    import genai_skopje.sql.shape as shape_mod
    from genai_skopje.sql.shape import DEFAULT_FULL_BUDGET_SHARE

    assert DEFAULT_FULL_BUDGET_SHARE == 0.65
    assert not hasattr(shape_mod, "_DEFAULT_FULL_BUDGET_SHARE")
    assert not hasattr(schema_mod, "_FULL_BUDGET_SHARE")
    assert inspect.signature(SqlSession.__init__).parameters["schema_full_budget_share"].default == DEFAULT_FULL_BUDGET_SHARE
    assert inspect.signature(schema_mod.render_schema).parameters["schema_full_budget_share"].default == DEFAULT_FULL_BUDGET_SHARE

    for mod in (engine_mod, schema_mod):
        tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
        literals_065 = [
            n for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, float) and n.value == 0.65
        ]
        assert literals_065 == [], f"{mod.__name__} still embeds literal 0.65"


def test_c74_multi_block_row_labels_one_to_one_names_and_timeseries_guards(tmp_path: Path) -> None:
    from genai_skopje.sql.shape import LongTableInfo, analyze_long_tables, register_wide_views

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()

    # 1) Multi-block workbook (`_block`, `row_label`, `year`, `gwh`) with `'Total'` in both blocks:
    #    wide view MUST keep both `_block` and `row_label` and NEVER merge `'Block A'` and `'Block B'`!
    eb_xlsx = _make_minimal_xlsx_gtfs([
        ["Block A", "year", "gwh"],
        ["Coal", 2022, 10.0], ["Coal", 2023, 11.0],
        ["Gas", 2022, 20.0], ["Gas", 2023, 22.0],
        ["Total", 2022, 30.0], ["Total", 2023, 33.0],
        [],
        ["Block B", "year", "gwh"],
        ["Coal", 2022, 4.0], ["Coal", 2023, 5.0],
        ["Gas", 2022, 6.0], ["Gas", 2023, 7.0],
        ["Total", 2022, 10.0], ["Total", 2023, 12.0],
    ], sheet_name="energy_blocks")
    s_eb = _make_source(data_dir, "energy_blocks.xlsx", eb_xlsx, "S_EB")

    # Staggered multi-block sheet with colliding nested `fuel` + `sub_tag` levels under `(_block, row_label)`:
    stag_xlsx = _make_minimal_xlsx_gtfs([
        ["Block A", "fuel", "sub_tag", "year", "gwh"],
        ["Sec 1", "Coal", "T1", 2022, 5.0], ["Sec 1", "Gas", "T2", 2023, 6.0],
        ["Sec 2", "Gas", "T2", 2022, 7.0], ["Sec 2", "Coal", "T1", 2023, 8.0],
        [],
        ["Block B", "fuel", "sub_tag", "year", "gwh"],
        ["Sec 1", "Gas", "T3", 2022, 3.0], ["Sec 1", "Coal", "T4", 2023, 4.0],
        ["Sec 2", "Coal", "T4", 2022, 2.0], ["Sec 2", "Gas", "T3", 2023, 9.0],
    ], sheet_name="staggered_blocks")
    s_stag = _make_source(data_dir, "staggered_blocks.xlsx", stag_xlsx, "S_STAG")

    # 2) Multi-block wide workbooks with 3 generator sections in `row_label` + `fuel` + `'Total'` rows:
    #    must NEVER pivot `row_label` as `key_col` and must NEVER build a `{table}_wide` merging blocks/sections!
    sections = ("Major power producers", "Other generators", "All generating companies")
    g51_yr_rows: list[list[object]] = []
    g51_ns_rows: list[list[object]] = []
    for b_idx, (blk, corner) in enumerate((("5.1a", "Generator"), ("5.1b", "Producer group")), start=1):
        if b_idx > 1:
            g51_yr_rows.append([])
            g51_ns_rows.append([])
        g51_yr_rows.extend(([blk], [corner, "fuel", "2022", "2023"]))
        g51_ns_rows.extend(([blk], [corner, "fuel", "output_twh"]))
        for s_idx, sec in enumerate(sections, start=1):
            for f_idx, fuel in enumerate(("Coal", "Gas", "Nuclear", "Total"), start=1):
                v22 = round(b_idx * 5.0 + s_idx * 2.0 + f_idx, 2)
                v23 = 17.74 if (blk == "5.1b" and sec == "All generating companies" and fuel == "Total") else v22 + 1.0
                g51_yr_rows.append([sec, fuel, v22, v23])
                g51_ns_rows.append([sec, fuel, v23])
            g51_ns_rows.append([sec, "Total", round(b_idx * 10.0 + s_idx, 2)])
    s_g51_yr = _make_source(
        data_dir, "gen_5_1b_years.xlsx", _make_minimal_xlsx_gtfs(g51_yr_rows, "gen_5_1b_years"), "S_G51Y",
    )
    s_g51_ns = _make_source(
        data_dir, "gen_5_1b_nested.xlsx", _make_minimal_xlsx_gtfs(g51_ns_rows, "gen_5_1b_nested"), "S_G51N",
    )

    # 3) Long panel with code + 1:1 authority name (`la_code`, `local_authority`, `year`, `miles`):
    #    `bus_miles_wide` MUST preserve both `la_code` and `local_authority` as columns!
    bm_lines = [
        "la_code,local_authority,year,miles",
        "E06000001,Hartlepool,2021,1.8", "E06000001,Hartlepool,2022,1.9", "E06000001,Hartlepool,2023,2.1",
        "E06000002,Middlesbrough,2021,3.4", "E06000002,Middlesbrough,2022,3.5", "E06000002,Middlesbrough,2023,3.7",
        "E06000003,Redcar,2021,2.2", "E06000003,Redcar,2022,2.4", "E06000003,Redcar,2023,2.5",
    ]
    s_bm = _make_source(data_dir, "bus_miles.csv", ("\n".join(bm_lines) + "\n").encode("utf-8"), "S_BM")

    # 4) Chronological time series `(date, time, active_power)` with > 5,000 rows where the first 5,000 rows
    #    contain only 4 dates ('1/1/2007'..'4/1/2007') out of 20 dates total: must NOT be classified as `eav`!
    hp_lines = ["date,time,active_power"]
    times_1260 = [f"{m // 60:02d}:{m % 60:02d}:00" for m in range(1260)]
    for day in range(1, 5):
        d_str = f"{day}/1/2007"
        for m_idx, t_str in enumerate(times_1260):
            hp_lines.append(f"{d_str},{t_str},{1.2 + (day * 0.1) + (m_idx % 7) * 0.05:.3f}")
    for day in range(5, 21):
        d_str = f"{day}/1/2007"
        for m_idx in range(20):
            hp_lines.append(f"{d_str},{times_1260[m_idx]},{1.5 + day * 0.02:.3f}")
    assert len(hp_lines) - 1 == 5360
    s_hp = _make_source(data_dir, "household_power.csv", ("\n".join(hp_lines) + "\n").encode("utf-8"), "S_HP")

    # Also test full-table distinct-key cap (> sample_limit) on non-temporal sorted EAV candidate:
    sb_lines = ["station,batch_tag,reading"]
    for b_i in range(1, 5):
        for st_i in range(1, 31):
            sb_lines.append(f"ST_{st_i:02d},Batch_{b_i:02d},{st_i * 1.5 + b_i}")
    for b_i in range(5, 21):
        for st_i in range(1, 6):
            sb_lines.append(f"ST_{st_i:02d},Batch_{b_i:02d},{st_i * 1.5 + b_i}")
    s_sb = _make_source(data_dir, "sorted_batches.csv", ("\n".join(sb_lines) + "\n").encode("utf-8"), "S_SB")

    # Also test clock-time column with companion `*_sec` column rejected as sole EAV entity:
    ts_solo = _make_source(
        data_dir,
        "clock_eav.csv",
        b"dep_time,metric,val\n08:00:00,A,1\n08:00:00,B,2\n09:00:00,A,3\n09:00:00,B,4\n",
        "S_CLK",
    )

    with SqlStore(data_dir, readers, tools, None) as store:
        m_eb = store.materialize(s_eb)
        m_stag = store.materialize(s_stag)
        m_g51_yr = store.materialize(s_g51_yr)
        m_g51_ns = store.materialize(s_g51_ns)
        m_bm = store.materialize(s_bm)
        m_hp = store.materialize(s_hp)
        m_sb = store.materialize(s_sb)
        m_clk = store.materialize(ts_solo)

        with SqlSession(
            [
                ("S1", m_eb), ("S2", m_g51_yr), ("S3", m_g51_ns),
                ("S4", m_bm), ("S5", m_hp), ("S6", m_stag), ("S7", m_clk),
            ],
            long_view_max_rows=6000,
        ) as sess:
            # Check 1: two `_block` blocks + `'Total'` row kept distinct in `energy_blocks_wide`!
            assert "energy_blocks" in sess.long_tables
            eb_info = sess.long_tables["energy_blocks"]
            assert eb_info.entity_cols == ("_block", "row_label")
            assert eb_info.wide_view_name == "energy_blocks_wide"
            assert eb_info.wide_view_cols[:2] == ("_block", "row_label")
            res_tot = sess.execute(
                "SELECT _block, row_label, gwh_2022, gwh_2023 "
                "FROM energy_blocks_wide WHERE row_label = 'Total' ORDER BY _block"
            )
            assert res_tot.ok, res_tot.error_message
            assert res_tot.rows == (
                ("Block A", "Total", 30.0, 33.0),
                ("Block B", "Total", 10.0, 12.0),
            )

            # Check 2: multi-block generator tables never pivot `row_label` or merge blocks/sections!
            assert "gen_5_1b_years" not in sess.long_tables
            assert "gen_5_1b_nested" not in sess.long_tables
            assert "staggered_blocks" not in sess.long_tables
            assert "clock_eav" not in sess.long_tables
            for bad_view in ("gen_5_1b_years_wide", "gen_5_1b_nested_wide", "household_power_wide"):
                r_bv = sess.execute(f"SELECT * FROM {bad_view}")
                assert not r_bv.ok and r_bv.error_code == "no_such_table"

            # Direct `register_wide_views` guard if a caller ever omitted `_block` or nested column from `entity_cols`:
            assert sess._conn is not None
            st_eb = next(t for t in sess.tables if t.sql_name == "energy_blocks")
            st_stag = next(t for t in sess.tables if t.sql_name == "staggered_blocks")
            bad_lmap = {
                "energy_blocks": LongTableInfo(
                    "energy_blocks", "year_rows", ("row_label",), "year", "INTEGER", ("gwh",), ("2022", "2023"),
                ),
                "staggered_blocks": LongTableInfo(
                    "staggered_blocks", "eav", ("_block", "row_label"), "fuel", "TEXT", ("gwh",), ("Coal", "Gas"),
                ),
            }
            assert register_wide_views(sess._conn, [st_eb, st_stag], bad_lmap, used_names=set()) == []

            # Check 3: `la_code` + `local_authority` both preserved in `bus_miles_wide`!
            bm_info = sess.long_tables["bus_miles"]
            assert bm_info.wide_view_name == "bus_miles_wide"
            assert "la_code" in bm_info.wide_view_cols and "local_authority" in bm_info.wide_view_cols
            res_bm = sess.execute(
                "SELECT la_code, local_authority, miles_2021, miles_2023 FROM bus_miles_wide ORDER BY la_code"
            )
            assert res_bm.ok and res_bm.rows == (
                ("E06000001", "Hartlepool", 1.8, 2.1),
                ("E06000002", "Middlesbrough", 3.4, 3.7),
                ("E06000003", "Redcar", 2.2, 2.5),
            )

            # Check 4a: chronological `(date, time, active_power)` is NOT classified as `eav`!
            assert "household_power" not in sess.long_tables

        # Check 4b: full-table distinct-key count (> sample_limit) rejects > long_max_keys keys across whole table:
        with SqlSession([("S1", m_sb)], long_tables=False) as sess_sb:
            assert sess_sb._conn is not None
            found_sb = analyze_long_tables(
                sess_sb._conn, sess_sb.tables, long_tables=True, long_max_keys=16, sample_limit=120,
            )
            assert found_sb == {}


def _build_c75_gtfs_zip() -> bytes:
    """Builds a realistic GTFS archive (6 routes, 12 services x ~304 days, 40 exceptions, 120 stops, 1200x20 stops)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        routes = ["route_id,agency_id,route_short_name,route_long_name,route_type"]
        for r_i in range(1, 7):
            routes.append(f"R{r_i},AG1,{r_i * 10},Line {r_i},3")
        zf.writestr("routes.txt", "\n".join(routes) + "\n")

        cal = ["service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date"]
        for s_i in range(1, 13):
            wd = 1 if s_i <= 8 else 0
            we = 1 if s_i > 8 else 0
            cal.append(f"SVC_{s_i:02d},{wd},{wd},{wd},{wd},{wd},{we},{we},20260101,20261031")
        zf.writestr("calendar.txt", "\n".join(cal) + "\n")

        cd = ["service_id,date,exception_type"]
        for e_i in range(40):
            svc = f"SVC_{(e_i % 12) + 1:02d}"
            dt = f"20260{3 + (e_i // 10)}{(e_i % 28) + 1:02d}"
            exc = 2 if (e_i % 2 == 0) else 1
            cd.append(f"{svc},{dt},{exc}")
        zf.writestr("calendar_dates.txt", "\n".join(cd) + "\n")

        stops = ["stop_id,stop_name,stop_lat,stop_lon"]
        for st_i in range(1, 121):
            stops.append(f"ST_{st_i:03d},Stop {st_i},{41.95 + st_i * 0.0005:.6f},{21.40 + st_i * 0.0005:.6f}")
        zf.writestr("stops.txt", "\n".join(stops) + "\n")

        trips = ["route_id,service_id,trip_id,direction_id,trip_headsign"]
        stimes = ["trip_id,stop_id,stop_sequence,arrival_time,departure_time"]
        for t_i in range(1, 1201):
            rid = f"R{((t_i - 1) % 6) + 1}"
            svc = f"SVC_{((t_i - 1) % 12) + 1:02d}"
            tid = f"TRIP_{t_i:05d}"
            trips.append(f"{rid},{svc},{tid},{t_i % 2},Centre")
            base_min = 360 + ((t_i - 1) % 15) * 60
            for seq in range(1, 21):
                m_tot = base_min + seq * 2
                hh, mm = m_tot // 60, m_tot % 60
                sid = f"ST_{((t_i + seq) % 120) + 1:03d}"
                stimes.append(f"{tid},{sid},{seq},{hh:02d}:{mm:02d}:00,{hh:02d}:{mm:02d}:30")
        zf.writestr("trips.txt", "\n".join(trips) + "\n")
        zf.writestr("stop_times.txt", "\n".join(stimes) + "\n")
    return buf.getvalue()


def _count_vm_ticks(
    conn: sqlite3.Connection, sql: str, step_quantum: int = 100,
) -> tuple[list[tuple[object, ...]], int]:
    ticks = 0

    def _tick() -> int:
        nonlocal ticks
        ticks += 1
        return 0

    conn.set_progress_handler(_tick, step_quantum)
    try:
        rows = conn.execute(sql).fetchall()
    finally:
        conn.set_progress_handler(None, 0)
    return rows, ticks


def test_c75_gtfs_no_analyze_and_low_vm_steps_on_active_services_joins(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    gtfs_src = _make_source(data_dir, "city_gtfs.zip", _build_c75_gtfs_zip(), "S_C75")

    with (
        SqlStore(data_dir, readers, tools, None, gtfs_indexes=True) as store_on,
        SqlStore(data_dir, readers, tools, None, gtfs_indexes=False) as store_off,
    ):
        mat_on = store_on.materialize(gtfs_src)
        mat_off = store_off.materialize(gtfs_src)
        assert mat_on.db_path is not None

        with closing(sqlite3.connect(f"{mat_on.db_path.as_uri()}?mode=ro", uri=True)) as ro_conn:
            assert ro_conn.execute("SELECT name FROM sqlite_master WHERE name = 'sqlite_stat1'").fetchall() == []
            gtfs_idxs = [
                r[0] for r in ro_conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'index' AND name LIKE 'idx_gtfs_%'"
                ).fetchall()
            ]
            assert len(gtfs_idxs) >= 7

        q1 = (
            "SELECT COUNT(*), MIN(first_departure_sec), MAX(last_arrival_sec) "
            "FROM gtfs_trips JOIN gtfs_active_services USING (service_id) "
            "WHERE iso_date = '2026-05-06' AND route_short_name = '10'"
        )
        q2 = (
            "SELECT COUNT(*) FROM trips t "
            "JOIN routes r ON t.route_id = r.route_id "
            "JOIN gtfs_active_services a ON t.service_id = a.service_id "
            "WHERE a.iso_date = '2026-05-06' AND r.route_short_name = '10'"
        )
        q3 = (
            "SELECT COUNT(*) FROM gtfs_trip_stops ts "
            "JOIN gtfs_active_services a ON ts.service_id = a.service_id "
            "WHERE a.iso_date = '2026-05-06' AND ts.route_short_name = '10' "
            "AND ts.departure_time_sec BETWEEN 28800 AND 36000"
        )

        with SqlSession([("S1", mat_on)], gtfs_indexes=True) as sess_on:
            assert sess_on._conn is not None
            plan_q1 = _explain_detail(sess_on._conn, q1)
            plan_q2 = _explain_detail(sess_on._conn, q2)
            assert "idx_gtfs_trips_service_id" in plan_q1
            assert "idx_gtfs_stop_times_trip_id_stop_sequence" in plan_q1
            # `gtfs_active_services` (`SCAN u`) must NOT be nested inside an outer `SCAN r` (`routes`) loop:
            top_q2 = [
                row[-1] for row in sess_on._conn.execute(f"EXPLAIN QUERY PLAN {q2}").fetchall() if row[1] == 0
            ]
            idx_u = next(i for i, d in enumerate(top_q2) if " u" in d or d.endswith("u"))
            idx_r = next(i for i, d in enumerate(top_q2) if "routes" in d or " r " in d)
            assert idx_u < idx_r, f"gtfs_active_services nested behind routes in Q2 plan: {top_q2}"

            r1, ticks_q1 = _count_vm_ticks(sess_on._conn, q1, 100)
            r2, ticks_q2 = _count_vm_ticks(sess_on._conn, q2, 100)
            r3, ticks_q3 = _count_vm_ticks(sess_on._conn, q3, 100)
            assert r1[0][0] > 0 and r1[0][0] == r2[0][0] and r3[0][0] > 0
            assert ticks_q1 < 3_000, f"Q1 took {ticks_q1} x 100 VM steps (expected < 3000)"
            assert ticks_q2 < 3_000, f"Q2 took {ticks_q2} x 100 VM steps (expected < 3000)"
            assert ticks_q3 < 3_000, f"Q3 took {ticks_q3} x 100 VM steps (expected < 3000)"

        # Guard: `gtfs_indexes=False` keeps exact baseline `CAST(...)` DDL in `gtfs_trips`!
        with SqlSession([("S1", mat_off)], gtfs_indexes=False) as sess_off:
            assert sess_off._conn is not None
            ddl_off = sess_off._conn.execute(
                "SELECT sql FROM sqlite_temp_master WHERE type = 'view' AND name = 'gtfs_trips'"
            ).fetchone()[0]
            assert 'CAST(tr."service_id" AS TEXT)' in ddl_off
            assert 'CAST(st."stop_sequence" AS INTEGER)' in ddl_off
            assert sess_off.execute(q1).rows == tuple(r1)


def test_c76_custom_integer_key_settings_plumbing_and_block_nested_int_collision(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()

    # (a) 1:1 custom INTEGER key column (`dept_tag` with `key_suffixes=("_tag",)`) preserved in `{table}_wide`:
    s_ok = _make_source(
        data_dir,
        "dept_panel.csv",
        (
            b"dept_name,dept_tag,year,budget\n"
            b"Roads,101,2022,50\nRoads,101,2023,55\n"
            b"Parks,102,2022,30\nParks,102,2023,35\n"
        ),
        "S_DOK",
    )

    # (b) Conflicting custom INTEGER key column (`dept_tag`) rejected by `register_wide_views` via `SqlSession`:
    s_bad = _make_source(
        data_dir,
        "dept_conflict.csv",
        (
            b"dept_name,dept_tag,year,budget\n"
            b"Roads,101,2022,50\nRoads,202,2023,55\n"
            b"Parks,202,2022,30\nParks,101,2023,35\n"
        ),
        "S_DBAD",
    )

    # (c) Multi-block workbook with nested conflicting INTEGER key column (`sub_tag`) rejected in analysis:
    ib_xlsx = _make_minimal_xlsx_gtfs([
        ["Block A", "sub_tag", "year", "gwh"],
        ["Sec 1", 10, 2022, 5.0], ["Sec 1", 20, 2023, 6.0],
        ["Sec 2", 20, 2022, 7.0], ["Sec 2", 10, 2023, 8.0],
        [],
        ["Block B", "sub_tag", "year", "gwh"],
        ["Sec 1", 20, 2022, 3.0], ["Sec 1", 10, 2023, 4.0],
        ["Sec 2", 10, 2022, 2.0], ["Sec 2", 20, 2023, 9.0],
    ], sheet_name="int_block_conflict")
    s_ib = _make_source(data_dir, "int_block_conflict.xlsx", ib_xlsx, "S_IB")

    with SqlStore(data_dir, readers, tools, None) as store:
        m_ok = store.materialize(s_ok)
        m_bad = store.materialize(s_bad)
        m_ib = store.materialize(s_ib)

        with SqlSession(
            [("S1", m_ok), ("S2", m_bad), ("S3", m_ib)],
            key_suffixes=("_tag",),
        ) as sess:
            ok_info = sess.long_tables["dept_panel"]
            assert ok_info.wide_view_name == "dept_panel_wide"
            assert ok_info.wide_view_cols == ("dept_name", "dept_tag", "budget_2022", "budget_2023")
            res_ok = sess.execute(
                "SELECT dept_name, dept_tag, budget_2022, budget_2023 FROM dept_panel_wide ORDER BY dept_name"
            )
            assert res_ok.ok and res_ok.rows == (
                ("Parks", 102, 30, 35),
                ("Roads", 101, 50, 55),
            )

            assert "dept_conflict" in sess.long_tables
            assert sess.long_tables["dept_conflict"].wide_view_name == ""
            res_bad = sess.execute("SELECT * FROM dept_conflict_wide")
            assert not res_bad.ok and res_bad.error_code == "no_such_table"

            assert "int_block_conflict" not in sess.long_tables
