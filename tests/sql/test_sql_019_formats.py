"""CTDD tests for Round 019 SQL format and GTFS upgrades (decision of 25.11.2026)."""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Source
from genai_skopje.locators import (
    Member,
    Section,
    TableCell,
    TableHeader,
    TableRow,
    evidence_problem,
    format_locator,
)
from genai_skopje.packing import SourceAlias, load_packing_settings
from genai_skopje.retrieval.config import load_retrieval_settings
from genai_skopje.retrieval.store import IndexStore
from genai_skopje.sql.documents import search_document_passages
from genai_skopje.sql.engine import SqlSession
from genai_skopje.sql.store import SQL_STORE_VERSION, SqlStore
from genai_skopje.tools.config import load_tool_settings


def _write_src(data_dir: Path, name: str, raw: bytes, sid: str) -> Source:
    rel = f"sources/{name.lstrip('/')}"
    full = data_dir / rel
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    return Source(sid, rel, "test", Path(name).name, "pub", "CC0", len(raw), sha)


def test_html_tables_materialize_numbers_percents_footnotes_and_cell_provenance(tmp_path: Path) -> None:
    assert SQL_STORE_VERSION == 17
    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    readers, tools = load_reader_settings(), load_tool_settings()

    html = (
        "<html><body>\n"
        "<h2>Municipal Green Inventory</h2>\n"
        "<p>Summary of surveyed urban trees and green areas.</p>\n"
        "<table>\n"
        "  <thead>\n"
        "    <tr><th>District</th><th>Revenue [1]</th><th>Trees [2]</th><th>Area (ha)</th><th>Share (%)*</th></tr>\n"
        "  </thead>\n"
        "  <tbody>\n"
        "    <tr><td>Centar</td><td>1,250.5 [a]</td><td>1 250 [1]</td><td>1.250,5</td><td>42.5% [b]</td></tr>\n"
        "    <tr><td>Karpos</td><td>2,400.0*</td><td>[x]</td><td>840,25</td><td>27.5%</td></tr>\n"
        "  </tbody>\n"
        "</table>\n"
        "<table>\n"
        "  <caption>Park Categories</caption>\n"
        "  <tr><th>Category</th><th>Portion</th></tr>\n"
        "  <tr><td>Urban park</td><td>60.0%</td></tr>\n"
        "  <tr><td>Pocket park</td><td>40.0%</td></tr>\n"
        "</table>\n"
        "</body></html>\n"
    ).encode("utf-8")
    src = _write_src(data_dir, "inventory.html", html, "S_HTML")
    sources_map = {src.source_id: src}

    with SqlStore(data_dir, readers, tools, cache_dir) as sstore:
        mat = sstore.materialize(src)
        assert mat.has_documents is True
        assert len(mat.tables) == 3
        t_inv, t_cat, t_mark = mat.tables
        assert (t_inv.locator_kind, t_inv.sheet_name, t_inv.title) == ("html_table", "1", "Municipal Green Inventory")
        assert (t_cat.locator_kind, t_cat.sheet_name, t_cat.title) == ("html_table", "2", "Park Categories")
        assert t_mark.original_name == "markers" and t_mark.locator_kind == "html_table"

        col_by_name = {c.name: c for c in t_inv.columns}
        assert col_by_name["revenue"].original == "Revenue" and col_by_name["revenue"].sql_type == "REAL"
        assert col_by_name["trees"].original == "Trees" and col_by_name["trees"].sql_type == "INTEGER"
        assert col_by_name["area_ha"].sql_type == "REAL"
        assert col_by_name["share_pct"].original == "Share (%)" and col_by_name["share_pct"].unit == "%"
        cat_cols = {c.name: c for c in t_cat.columns}
        assert cat_cols["portion"].sql_type == "REAL" and cat_cols["portion"].unit == "%"

        with SqlSession([("S1", mat)]) as sess:
            rows = sess.execute(
                f"SELECT district, revenue, trees, area_ha, share_pct FROM {t_inv.name} ORDER BY _row"
            ).rows
            assert rows == (
                ("Centar", 1250.5, 1250, 1250.5, 42.5),
                ("Karpos", 2400.0, None, 840.25, 27.5),
            )
            cat_rows = sess.execute(f"SELECT category, portion FROM {t_cat.name} ORDER BY _row").rows
            assert cat_rows == (("Urban park", 60.0), ("Pocket park", 40.0))

            m_rows = sess.execute(
                f"SELECT _row, table_name, col_name, row_label, marker FROM {t_mark.name} ORDER BY _row, col_name"
            ).rows
            markers_set = {(r[0], r[2], r[3], r[4]) for r in m_rows}
            assert (1, "revenue", "Centar", "[a]") in markers_set
            assert (1, "trees", "Centar", "[1]") in markers_set
            assert (1, "share_pct", "Centar", "[b]") in markers_set
            assert (2, "revenue", "Karpos", "*") in markers_set
            assert (2, "trees", "Karpos", "[x]") in markers_set

        # Cell-level, row-level, header-level, and markers provenance all verify cleanly via evidence_problem!
        with SqlSession([("S1", mat)]) as sess_cell:
            res_c = sess_cell.execute(f"SELECT _row, trees FROM {t_inv.name} WHERE district = 'Centar'")
            assert res_c.rows == ((1, 1250),)
            prov_c = sess_cell.provenance()
            assert prov_c[-1].locator == TableCell("1", 1, "Trees")
            for ev in sess_cell.evidence_lines(sources_map, max_citations=5, max_claim_chars=180):
                assert evidence_problem(ev, sources_map, data_dir, readers) is None

        with SqlSession([("S1", mat)]) as sess_row:
            sess_row.execute(f"SELECT * FROM {t_inv.name} WHERE district = 'Karpos'")
            assert sess_row.provenance()[-1].locator == TableRow("1", 2)
            for ev in sess_row.evidence_lines(sources_map, max_citations=5, max_claim_chars=180):
                assert evidence_problem(ev, sources_map, data_dir, readers) is None

        with SqlSession([("S1", mat)]) as sess_agg:
            sess_agg.execute(f"SELECT SUM(area_ha) FROM {t_inv.name}")
            assert sess_agg.provenance()[-1].locator == TableHeader("1")
            for ev in sess_agg.evidence_lines(sources_map, max_citations=5, max_claim_chars=180):
                assert evidence_problem(ev, sources_map, data_dir, readers) is None

        with SqlSession([("S1", mat)]) as sess_mk:
            sess_mk.execute(f"SELECT _row, table_name, marker FROM {t_mark.name} WHERE row_label = 'Karpos'")
            assert sess_mk.provenance()[-1].locator == TableRow("1", 2)
            for ev in sess_mk.evidence_lines(sources_map, max_citations=5, max_claim_chars=180):
                assert evidence_problem(ev, sources_map, data_dir, readers) is None


def test_html_source_and_zip_member_keep_document_passages_alongside_sql_tables(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    readers = load_reader_settings()
    retrieval = load_retrieval_settings()
    tools = load_tool_settings()
    packing = load_packing_settings()

    standalone_html = (
        "<html><body>\n"
        "<h1>Methodology</h1>\n"
        "<p>Private courtyards smaller than 50 square metres are excluded from canopy totals.</p>\n"
        "<h2>Survey Table</h2>\n"
        "<table><tr><th>Zone</th><th>Trees</th></tr><tr><td>Z1</td><td>120</td></tr></table>\n"
        "</body></html>\n"
    ).encode("utf-8")
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w") as zf:
        zf.writestr(
            "docs/overview.html",
            "<html><body>\n"
            "<h2>Buffer Rules</h2>\n"
            "<p>Riparian buffer strips narrower than 2.5 metres are omitted from the cadastre.</p>\n"
            "<table><tr><th>Strip</th><th>Width</th></tr><tr><td>B1</td><td>4.5</td></tr></table>\n"
            "</body></html>\n",
        )
    pure_prose_html = b"<html><body><h1>Only Prose</h1><p>No tables here.</p></body></html>\n"

    s_html = _write_src(data_dir, "method.html", standalone_html, "S_H1")
    s_zip = _write_src(data_dir, "bundle.zip", zip_buf.getvalue(), "S_Z1")
    s_prose = _write_src(data_dir, "prose.html", pure_prose_html, "S_P1")
    sources_map = {s.source_id: s for s in (s_html, s_zip, s_prose)}

    with IndexStore(data_dir, readers, retrieval, cache_dir, tools) as istore, SqlStore(
        data_dir, readers, tools, cache_dir
    ) as sstore:
        m_html = sstore.materialize(s_html)
        m_zip = sstore.materialize(s_zip)
        m_prose = sstore.materialize(s_prose)

        assert m_prose.tables == () and m_prose.db_path is None
        assert m_html.tables and m_html.has_documents is True
        assert m_zip.tables and m_zip.has_documents is True
        assert m_zip.tables[0].locator_kind == "member_html_table"

        aliases = (
            SourceAlias("S1", s_html.source_id, s_html.original_file, "html", None, ()),
            SourceAlias("S2", s_zip.source_id, s_zip.original_file, "zip", None, ()),
        )
        mats = {s_html.source_id: m_html, s_zip.source_id: m_zip}
        doc_res = search_document_passages(
            "Which private courtyards and riparian buffer strips are excluded?",
            aliases, mats, sources_map, istore, packing,
        )
        locs = [p.locator for p in doc_res.passages]
        assert any(isinstance(loc, Section) and loc.title == "Methodology" for loc in locs)
        assert any(
            isinstance(loc, Member)
            and loc.member == "docs/overview.html"
            and isinstance(loc.locator, Section)
            and loc.locator.title == "Buffer Rules"
            for loc in locs
        )
        for p in doc_res.passages:
            ev = f"{p.source_id} | {p.original_file}, {format_locator(p.locator)} | rule"
            assert evidence_problem(ev, sources_map, data_dir, readers) is None

        with SqlSession([("S2", m_zip)]) as sess_z:
            sess_z.execute(f"SELECT _row, width FROM {m_zip.tables[0].name}")
            assert sess_z.provenance()[-1].locator == Member("docs/overview.html", TableCell("1", 1, "Width"))
            for ev in sess_z.evidence_lines(sources_map, max_citations=5, max_claim_chars=180):
                assert evidence_problem(ev, sources_map, data_dir, readers) is None


def test_gtfs_trips_view_one_row_per_trip_over_24h_and_noncontiguous_sequences(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()

    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr(
            "routes.txt",
            "route_id,route_short_name,route_type\nR1,5A,3\n",
        )
        zf.writestr(
            "stops.txt",
            "stop_id,stop_name\nST_A,Central Station\nST_B,Midway\nST_C,Night Depot\n",
        )
        zf.writestr(
            "trips.txt",
            "route_id,service_id,trip_id,direction_id,trip_headsign\n"
            "R1,WK,T_NIGHT,0,Depot Express\n"
            "R1,WK,T_EMPTY,1,Unscheduled\n",
        )
        # Non-contiguous stop_sequence (2 vs 10 — string sort would get 10 < 2 wrong!) and >24:00:00 arrival!
        zf.writestr(
            "stop_times.txt",
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            "T_NIGHT,25:15:00,25:16:00,ST_C,10\n"
            "T_NIGHT,23:50:00,23:52:00,ST_A,2\n"
            "T_NIGHT,24:30:00,24:31:00,ST_B,5\n",
        )
    s_gtfs = _write_src(data_dir, "gtfs.zip", zbuf.getvalue(), "S_GTFS")
    sources_map = {s_gtfs.source_id: s_gtfs}

    with SqlStore(data_dir, readers, tools, None) as sstore:
        mat = sstore.materialize(s_gtfs)
        with SqlSession([("S1", mat)]) as sess:
            view_names = [v[0] for v in sess.helper_views]
            assert view_names[0] == "gtfs_trips"
            expected_cols = (
                "trip_id", "service_id", "route_id", "route_short_name", "route_type",
                "direction_id", "trip_headsign", "first_stop_id", "first_stop_name",
                "last_stop_id", "last_stop_name", "first_departure_time", "first_departure_sec",
                "last_arrival_time", "last_arrival_sec", "stop_count",
            )
            assert sess.helper_views[0][1] == expected_cols

            res = sess.execute("SELECT * FROM gtfs_trips ORDER BY trip_id")
            assert res.columns == expected_cols
            assert res.rows == (
                (
                    "T_EMPTY", "WK", "R1", "5A", 3, 1, "Unscheduled",
                    None, None, None, None, None, None, None, None, 0,
                ),
                (
                    "T_NIGHT", "WK", "R1", "5A", 3, 0, "Depot Express",
                    "ST_A", "Central Station", "ST_C", "Night Depot",
                    "23:52:00", 23 * 3600 + 52 * 60,
                    "25:15:00", 25 * 3600 + 15 * 60,
                    3,
                ),
            )
            for ev in sess.evidence_lines(sources_map, max_citations=5, max_claim_chars=180):
                assert evidence_problem(ev, sources_map, data_dir, readers) is None

    # Also check minimal GTFS without optional routes/stops/stop_sequence columns emits NULLs cleanly.
    zmin = io.BytesIO()
    with zipfile.ZipFile(zmin, "w") as zf:
        zf.writestr("trips.txt", "trip_id,service_id\nT1,S1\n")
        zf.writestr("stop_times.txt", "trip_id,stop_id,departure_time,arrival_time\nT1,P1,08:00:00,08:00:00\nT1,P2,08:10:00,08:10:00\n")
    s_min = _write_src(data_dir, "min_gtfs.zip", zmin.getvalue(), "S_MIN")
    with SqlStore(data_dir, readers, tools, None) as sstore:
        m_min = sstore.materialize(s_min)
        with SqlSession([("S1", m_min)]) as sess_m:
            row_m = sess_m.execute(
                "SELECT trip_id, route_short_name, first_stop_id, first_stop_name, last_stop_id, stop_count FROM gtfs_trips"
            ).rows[0]
            assert row_m == ("T1", None, "P1", None, "P2", 2)


def test_gtfs_active_services_combines_calendar_and_exceptions_and_handles_missing_calendar(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()

    # 1. Feed with calendar (numeric service_id 10) + calendar_dates (removes 20260504, adds 20260510 & new TEXT service 'HOL').
    z1 = io.BytesIO()
    with zipfile.ZipFile(z1, "w") as zf:
        zf.writestr(
            "calendar.txt",
            "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            "10,1,0,0,0,0,0,0,20260504,20260511\n",
        )
        zf.writestr(
            "calendar_dates.txt",
            "service_id,date,exception_type\n"
            "10,20260504,2\n"
            "10,20260520,1\n"
            "HOL,20260505,1\n",
        )
        zf.writestr("trips.txt", "trip_id,service_id\nT1,10\nT2,HOL\n")
        zf.writestr("stop_times.txt", "trip_id,stop_id\nT1,S1\nT2,S1\n")

    # 2. Feed WITHOUT calendar.txt (only calendar_dates.txt).
    z2 = io.BytesIO()
    with zipfile.ZipFile(z2, "w") as zf:
        zf.writestr(
            "calendar_dates.txt",
            "service_id,date,exception_type\nSV1,2026-06-01,1\nSV1,2026-06-02,2\n",
        )
        zf.writestr("trips.txt", "trip_id,service_id\nT9,SV1\n")
        zf.writestr("stop_times.txt", "trip_id,stop_id\nT9,S1\n")

    # 3. Feed with ONLY calendar.txt (no calendar_dates.txt).
    z3 = io.BytesIO()
    with zipfile.ZipFile(z3, "w") as zf:
        zf.writestr(
            "calendar.txt",
            "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            "W,0,0,0,0,1,0,0,20260501,20260503\n",
        )

    s1 = _write_src(data_dir, "g1.zip", z1.getvalue(), "SG1")
    s2 = _write_src(data_dir, "g2.zip", z2.getvalue(), "SG2")
    s3 = _write_src(data_dir, "g3.zip", z3.getvalue(), "SG3")

    with SqlStore(data_dir, readers, tools, None) as sstore:
        with SqlSession([("S1", sstore.materialize(s1))]) as sess1:
            act1 = set(sess1.execute("SELECT service_id, iso_date FROM gtfs_active_services").rows)
            # 2026-05-04 Monday removed (2); 2026-05-11 Monday kept; 2026-05-20 added outside range; 'HOL' added!
            assert act1 == {("10", "2026-05-11"), ("10", "2026-05-20"), ("HOL", "2026-05-05")}
            joined = sess1.execute(
                "SELECT trip_id FROM gtfs_trips JOIN gtfs_active_services USING (service_id) "
                "WHERE iso_date = '2026-05-05'"
            ).rows
            assert joined == (("T2",),)

        with SqlSession([("S1", sstore.materialize(s2))]) as sess2:
            act2 = sess2.execute("SELECT service_id, service_date, iso_date FROM gtfs_active_services").rows
            assert act2 == (("SV1", 20260601, "2026-06-01"),)

        with SqlSession([("S1", sstore.materialize(s3))]) as sess3:
            act3 = sess3.execute("SELECT service_id, iso_date FROM gtfs_active_services").rows
            assert act3 == (("W", "2026-05-01"),)


def test_multi_feed_gtfs_assigns_distinct_prefixes_to_all_feeds(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()

    # Case A: Single ZIP containing two GTFS subdirectories (`bus/` and `tram/`).
    z_multi = io.BytesIO()
    with zipfile.ZipFile(z_multi, "w") as zf:
        zf.writestr("bus/trips.txt", "trip_id,service_id\nB1,SB\nB2,SB\n")
        zf.writestr("bus/stop_times.txt", "trip_id,stop_id\nB1,S1\nB2,S2\n")
        zf.writestr("bus/calendar_dates.txt", "service_id,date,exception_type\nSB,20260501,1\n")
        zf.writestr("tram/trips.txt", "trip_id,service_id\nTR1,ST\n")
        zf.writestr("tram/stop_times.txt", "trip_id,stop_id\nTR1,T1\n")
        zf.writestr("tram/calendar_dates.txt", "service_id,date,exception_type\nST,20260501,1\n")
    s_multi = _write_src(data_dir, "transit_bundle.zip", z_multi.getvalue(), "S_MULTI")

    # Case B: One GTFS ZIP (`S1`) + loose GTFS `.txt` files (`S2`, `S3`) -> BOTH feeds get distinct prefixes!
    s_loose_tr = _write_src(data_dir, "trips.txt", b"trip_id,service_id\nL1,SL\n", "S_LTR")
    s_loose_st = _write_src(data_dir, "stop_times.txt", b"trip_id,stop_id\nL1,LS1\n", "S_LST")

    with SqlStore(data_dir, readers, tools, None) as sstore:
        m_multi = sstore.materialize(s_multi)
        with SqlSession([("S1", m_multi)]) as sess_a:
            views_a = [v[0] for v in sess_a.helper_views]
            assert "bus_gtfs_trips" in views_a and "tram_gtfs_trips" in views_a
            assert "bus_gtfs_active_services" in views_a and "tram_gtfs_active_services" in views_a
            assert sess_a.execute("SELECT COUNT(*) FROM bus_gtfs_trips").rows == ((2,),)
            assert sess_a.execute("SELECT COUNT(*) FROM tram_gtfs_trips").rows == ((1,),)

        # Two multi-subdir ZIPs sharing the same subdir names (`bus/`, `tram/`) disambiguate colliding prefixes!
        s_multi2 = _write_src(data_dir, "transit_bundle_2.zip", z_multi.getvalue(), "S_MULTI2")
        m_multi2 = sstore.materialize(s_multi2)
        with SqlSession([("S1", m_multi), ("S2", m_multi2)]) as sess_dup:
            dup_views = [v[0] for v in sess_dup.helper_views if v[0].endswith("gtfs_trips")]
            assert "bus_gtfs_trips" in dup_views and "s2_bus_gtfs_trips" in dup_views

        z_single = io.BytesIO()
        with zipfile.ZipFile(z_single, "w") as zf:
            zf.writestr("trips.txt", "trip_id,service_id\nZ1,SZ\n")
            zf.writestr("stop_times.txt", "trip_id,stop_id\nZ1,ZS1\n")
        s_single = _write_src(data_dir, "metro.zip", z_single.getvalue(), "S_MET")
        m_single = sstore.materialize(s_single)
        m_ltr = sstore.materialize(s_loose_tr)
        m_lst = sstore.materialize(s_loose_st)
        with SqlSession([("S1", m_single), ("S2", m_ltr), ("S3", m_lst)]) as sess_b:
            views_b = [v[0] for v in sess_b.helper_views]
            trips_views = [v for v in views_b if v.endswith("gtfs_trips")]
            assert len(trips_views) == 2
            assert all(v != "gtfs_trips" for v in trips_views)
            assert "s1_gtfs_trips" in trips_views and "s2_gtfs_trips" in trips_views


def test_render_schema_puts_gtfs_views_first_in_full_and_compacts_raw_gtfs_tables(tmp_path: Path) -> None:
    from genai_skopje.sql.schema import render_schema

    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()

    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("agency.txt", "agency_id,agency_name\nAG1,City Transit\n")
        zf.writestr("routes.txt", "route_id,route_short_name,route_type\nR1,15,3\n")
        zf.writestr("stops.txt", "stop_id,stop_name\nS1,Park\nS2,Center\n")
        zf.writestr("trips.txt", "route_id,service_id,trip_id,direction_id,trip_headsign\nR1,WK,T1,0,Center\n")
        zf.writestr(
            "stop_times.txt",
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            "T1,08:00:00,08:00:00,S1,1\nT1,08:25:00,08:25:00,S2,2\n",
        )
        zf.writestr(
            "calendar.txt",
            "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            "WK,1,1,1,1,1,0,0,20260504,20260508\n",
        )
        zf.writestr("calendar_dates.txt", "service_id,date,exception_type\nWK,20260509,1\n")
    s_gtfs = _write_src(data_dir, "gtfs_full.zip", zbuf.getvalue(), "S_GF")

    with SqlStore(data_dir, readers, tools, None) as sstore:
        mat = sstore.materialize(s_gtfs)
        with SqlSession([("S1", mat)]) as sess:
            rs = render_schema(sess, "How many trips run on 2026-05-04?", packing, max_tokens=4500, sample_rows=3)
            # 1. Helper views block comes FIRST, before any Table block!
            assert rs.text.startswith("Helper views:\n")
            first_tbl_pos = rs.text.index("Table ")
            assert rs.text.index("Helper views:") < first_tbl_pos
            # 2. Full gtfs_trips columns, sample rows, and date JOIN rule are shown.
            assert "gtfs_trips(" in rs.text and "first_departure_sec" in rs.text and "stop_count" in rs.text
            assert "Sample: trip_id=T1" in rs.text
            assert (
                "Rule: trips on a date = gtfs_trips JOIN gtfs_active_services USING (service_id) "
                "WHERE iso_date = 'YYYY-MM-DD' (or service_date = YYYYMMDD)."
            ) in rs.text
            # 3. Non-raw GTFS tables (agency, routes, stops) stay full; raw 4 tables are compacted under Other tables!
            assert "Table routes " in rs.text and "Table stops " in rs.text and "Table agency " in rs.text
            for raw_t in ("trips", "stop_times", "calendar", "calendar_dates"):
                assert f"Table {raw_t} " not in rs.text
                assert f"- {raw_t} (" in rs.text
            assert "Other tables:\n" in rs.text


def test_render_schema_shows_all_prefixed_views_across_multiple_gtfs_feeds(tmp_path: Path) -> None:
    from genai_skopje.sql.schema import render_schema

    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()

    def _feed_zip(prefix_id: str) -> bytes:
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w") as zf:
            zf.writestr("routes.txt", f"route_id,route_short_name,route_type\n{prefix_id}_R,10,3\n")
            zf.writestr("trips.txt", f"route_id,service_id,trip_id\n{prefix_id}_R,{prefix_id}_S,{prefix_id}_T1\n")
            zf.writestr(
                "stop_times.txt",
                f"trip_id,stop_id,departure_time,arrival_time,stop_sequence\n"
                f"{prefix_id}_T1,{prefix_id}_P1,07:00:00,07:15:00,1\n",
            )
            zf.writestr("calendar_dates.txt", f"service_id,date,exception_type\n{prefix_id}_S,20260501,1\n")
        return b.getvalue()

    s_bus = _write_src(data_dir, "bus_feed.zip", _feed_zip("BUS"), "S_BUS")
    s_tram = _write_src(data_dir, "tram_feed.zip", _feed_zip("TRAM"), "S_TRAM")

    with SqlStore(data_dir, readers, tools, None) as sstore:
        mb = sstore.materialize(s_bus)
        mt = sstore.materialize(s_tram)
        with SqlSession([("S1", mb), ("S2", mt)]) as sess:
            rs = render_schema(sess, "Compare bus and tram trips on 2026-05-01", packing, max_tokens=4500, sample_rows=2)
            assert rs.text.startswith("Helper views:\n") or "Helper views:\n" in rs.text.splitlines()[:3]
            for pfx in ("s1_", "s2_"):
                assert f"- {pfx}gtfs_trips(" in rs.text
                assert f"- {pfx}gtfs_active_services(" in rs.text
                assert f"- {pfx}gtfs_trip_stops(" in rs.text
            assert "Sample: trip_id=BUS_T1" in rs.text and "Sample: trip_id=TRAM_T1" in rs.text
            for st in sess.tables:
                if st.sql_name in sess.gtfs_raw_tables:
                    assert f"Table {st.sql_name} " not in rs.text
                    assert f"- {st.sql_name} (" in rs.text


def _gtfs_feed_zip(*, with_lookups: bool) -> bytes:
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        if with_lookups:
            zf.writestr("agency.txt", "agency_id,agency_name\nAG1,City Transit\n")
            zf.writestr("routes.txt", "route_id,route_short_name,route_type\nR1,15,3\n")
            zf.writestr("stops.txt", "stop_id,stop_name\nS1,Park\nS2,Center\n")
        zf.writestr("trips.txt", "route_id,service_id,trip_id,direction_id,trip_headsign\nR1,WK,T1,0,Center\n")
        zf.writestr(
            "stop_times.txt",
            "trip_id,arrival_time,departure_time,stop_id,stop_sequence\n"
            "T1,08:00:00,08:00:00,S1,1\nT1,08:25:00,08:25:00,S2,2\n",
        )
        zf.writestr(
            "calendar.txt",
            "service_id,monday,tuesday,wednesday,thursday,friday,saturday,sunday,start_date,end_date\n"
            "WK,1,1,1,1,1,0,0,20260504,20260508\n",
        )
    return zbuf.getvalue()


def _render_gtfs_and_permits(tmp_path: Path, compact: frozenset[str], question: str, max_tokens: int = 400):
    from genai_skopje.sql.schema import render_schema

    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()
    s_gtfs = _write_src(data_dir, "gtfs.zip", _gtfs_feed_zip(with_lookups=True), "S_G")
    s_csv = _write_src(data_dir, "permits.csv", b"permit,zone,height\nP1,1,14\nP2,2,9\n", "S_X")
    with SqlStore(data_dir, readers, tools, None) as sstore:
        mats = [("S1", sstore.materialize(s_gtfs)), ("S2", sstore.materialize(s_csv))]
        with SqlSession(mats) as sess:
            return render_schema(
                sess, question, packing, max_tokens=max_tokens, sample_rows=2, compact_source_ids=compact,
            )


def test_render_schema_skips_gtfs_views_first_when_every_raw_gtfs_table_is_listed_by_name(tmp_path: Path) -> None:
    rs = _render_gtfs_and_permits(tmp_path, frozenset({"S_G"}), "Average tree height in permits.csv?")
    assert "Table permits [" in rs.text
    assert "Table trips " not in rs.text


def test_guard_render_schema_keeps_gtfs_views_first_when_the_gtfs_source_is_named(tmp_path: Path) -> None:
    rs = _render_gtfs_and_permits(
        tmp_path, frozenset({"S_X"}), "How many trips run on 2026-05-04?", max_tokens=4500,
    )
    assert rs.text.index("Helper views:\n") < rs.text.index("Table ")
    assert "- gtfs_trips(" in rs.text and "Table trips " not in rs.text
    assert "Table permits [" not in rs.text and "- permits (" in rs.text


def test_guard_render_schema_keeps_gtfs_views_first_in_a_gtfs_only_session_listed_by_name(tmp_path: Path) -> None:
    from genai_skopje.sql.schema import render_schema

    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()
    s_gtfs = _write_src(data_dir, "gtfs_only.zip", _gtfs_feed_zip(with_lookups=False), "S_GO")
    with SqlStore(data_dir, readers, tools, None) as sstore:
        with SqlSession([("S1", sstore.materialize(s_gtfs))]) as sess:
            q = "How many trips run on 2026-05-04?"
            plain = render_schema(sess, q, packing, max_tokens=4500, sample_rows=2)
            compact = render_schema(
                sess, q, packing, max_tokens=4500, sample_rows=2, compact_source_ids=frozenset({"S_GO"}),
            )
    assert compact == plain
    assert plain.text.startswith("Helper views:\n") and "- gtfs_trips(" in plain.text


def test_pdf_table_materializes_into_sql_with_verified_locator_and_keeps_passages(tmp_path: Path) -> None:
    from genai_skopje.locators import Page, PageTable, PageTableRow
    from pdffixtures import positioned_pdf, text_pdf

    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    readers = load_reader_settings()
    retrieval = load_retrieval_settings()
    tools = load_tool_settings()
    packing = load_packing_settings()

    pdf_with_table = positioned_pdf([
        [
            (72, 752, "Methodology: hedgerows narrower than 1.5 metres are excluded from the tally."),
            (72, 724, "Table 1: Canopy Survey"),
            (72, 706, "Zone"), (185, 706, "Trees [1]"), (295, 706, "Area (ha)"), (415, 706, "Share (%)*"),
            (72, 690, "Centar"), (185, 690, "1,250 [a]"), (295, 690, "45.5"), (415, 690, "60.0%"),
            (72, 674, "Karpos"), (185, 674, "[x]"), (295, 674, "30.0"), (415, 674, "40.0%"),
        ],
    ], compress=True)

    annex_pdf = positioned_pdf([
        [
            (72, 750, "Annex rule: street planters under 2 square metres are omitted from the annex."),
            (72, 720, "Corridor"), (220, 720, "Stems"),
            (72, 704, "Vardar Quay"), (220, 704, "340"),
            (72, 688, "Ilindenska"), (220, 688, "210"),
        ],
    ])
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("reports/annex.pdf", annex_pdf)

    pure_prose_pdf = text_pdf([["Pure narrative report without any aligned tabular columns."]])

    s_pdf = _write_src(data_dir, "survey.pdf", pdf_with_table, "S_PDF")
    s_zip = _write_src(data_dir, "annex_pkg.zip", zbuf.getvalue(), "S_ZPDF")
    s_prose = _write_src(data_dir, "narrative.pdf", pure_prose_pdf, "S_PPDF")
    sources_map = {s.source_id: s for s in (s_pdf, s_zip, s_prose)}

    with IndexStore(data_dir, readers, retrieval, cache_dir, tools) as istore, SqlStore(
        data_dir, readers, tools, cache_dir
    ) as sstore:
        m_pdf = sstore.materialize(s_pdf)
        m_zip = sstore.materialize(s_zip)
        m_prose = sstore.materialize(s_prose)

        assert m_prose.tables == () and m_prose.db_path is None
        assert len(m_pdf.tables) == 2 and m_pdf.has_documents is True
        t_can, t_mk = m_pdf.tables
        assert (t_can.locator_kind, t_can.sheet_name, t_can.title) == ("pdf_table", "1:1", "Table 1: Canopy Survey")
        assert t_mk.original_name == "markers" and t_mk.locator_kind == "pdf_table"

        assert len(m_zip.tables) == 1 and m_zip.has_documents is True
        assert m_zip.tables[0].locator_kind == "member_pdf_table"
        assert m_zip.tables[0].sheet_name == "1:1"

        with SqlSession([("S1", m_pdf)]) as sess:
            rows = sess.execute(f"SELECT zone, trees, area_ha, share_pct FROM {t_can.name} ORDER BY _row").rows
            assert rows == (("Centar", 1250, 45.5, 60.0), ("Karpos", None, 30.0, 40.0))

        with SqlSession([("S1", m_pdf)]) as sess_row:
            sess_row.execute(f"SELECT _row, trees FROM {t_can.name} WHERE zone = 'Centar'")
            assert sess_row.provenance()[-1].locator == PageTableRow(1, 1, 1)
            for ev in sess_row.evidence_lines(sources_map, max_citations=5, max_claim_chars=180):
                assert evidence_problem(ev, sources_map, data_dir, readers) is None

        with SqlSession([("S1", m_pdf)]) as sess_agg:
            sess_agg.execute(f"SELECT SUM(area_ha) FROM {t_can.name}")
            assert sess_agg.provenance()[-1].locator == PageTable(1, 1)
            for ev in sess_agg.evidence_lines(sources_map, max_citations=5, max_claim_chars=180):
                assert evidence_problem(ev, sources_map, data_dir, readers) is None

        with SqlSession([("S1", m_pdf)]) as sess_mk:
            sess_mk.execute(f"SELECT _row, marker FROM {t_mk.name} WHERE row_label = 'Karpos'")
            assert sess_mk.provenance()[-1].locator == PageTableRow(1, 1, 2)
            for ev in sess_mk.evidence_lines(sources_map, max_citations=5, max_claim_chars=180):
                assert evidence_problem(ev, sources_map, data_dir, readers) is None

        with SqlSession([("S2", m_zip)]) as sess_z:
            sess_z.execute(f"SELECT _row, stems FROM {m_zip.tables[0].name} WHERE corridor = 'Vardar Quay'")
            assert sess_z.provenance()[-1].locator == Member("reports/annex.pdf", PageTableRow(1, 1, 1))
            for ev in sess_z.evidence_lines(sources_map, max_citations=5, max_claim_chars=180):
                assert evidence_problem(ev, sources_map, data_dir, readers) is None

        # Document passages for both standalone PDF and ZIP PDF member remain searchable!
        aliases = (
            SourceAlias("S1", s_pdf.source_id, s_pdf.original_file, "pdf", None, ()),
            SourceAlias("S2", s_zip.source_id, s_zip.original_file, "zip", None, ()),
        )
        mats = {s_pdf.source_id: m_pdf, s_zip.source_id: m_zip}
        doc_res = search_document_passages(
            "Which hedgerows and street planters are excluded or omitted?",
            aliases, mats, sources_map, istore, packing,
        )
        locs = [p.locator for p in doc_res.passages]
        assert Page(1) in locs
        assert Member("reports/annex.pdf", Page(1)) in locs
        for p in doc_res.passages:
            ev = f"{p.source_id} | {p.original_file}, {format_locator(p.locator)} | rule"
            assert evidence_problem(ev, sources_map, data_dir, readers) is None


def test_guard_html_and_pdf_switches_off_preserve_pure_document_behavior(tmp_path: Path) -> None:
    from pdffixtures import positioned_pdf

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()

    html_raw = b"<html><body><table><tr><th>A</th><th>B</th></tr><tr><td>x</td><td>1</td></tr></table></body></html>\n"
    pdf_raw = positioned_pdf([
        [
            (72, 740, "ColA"), (220, 740, "ColB"),
            (72, 724, "Row1"), (220, 724, "10"),
            (72, 708, "Row2"), (220, 708, "20"),
        ],
    ])
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("t.html", html_raw)
        zf.writestr("t.pdf", pdf_raw)

    s_html = _write_src(data_dir, "off.html", html_raw, "S_HOFF")
    s_pdf = _write_src(data_dir, "off.pdf", pdf_raw, "S_POFF")
    s_zip = _write_src(data_dir, "off.zip", zbuf.getvalue(), "S_ZOFF")

    with SqlStore(data_dir, readers, tools, tmp_path / "cache", html_tables=False, pdf_tables=False) as sstore:
        for src in (s_html, s_pdf, s_zip):
            mat = sstore.materialize(src)
            assert mat.tables == () and mat.db_path is None


def test_guard_gtfs_trips_switch_off_preserves_legacy_gtfs_views_and_schema(tmp_path: Path) -> None:
    from genai_skopje.sql.schema import render_schema

    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()

    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("routes.txt", "route_id,route_short_name,route_type\nR1,5A,3\n")
        zf.writestr("trips.txt", "route_id,service_id,trip_id\nR1,WK,T1\n")
        zf.writestr("stop_times.txt", "trip_id,stop_id,departure_time,arrival_time\nT1,S1,08:00:00,08:00:00\n")
        zf.writestr("calendar_dates.txt", "service_id,date,exception_type\nWK,20260501,1\n")
    s_gtfs = _write_src(data_dir, "legacy_gtfs.zip", zbuf.getvalue(), "S_LGTFS")

    with SqlStore(data_dir, readers, tools, None) as sstore:
        mat = sstore.materialize(s_gtfs)
        with SqlSession([("S1", mat)], gtfs_trips_view=False) as sess:
            view_names = [v[0] for v in sess.helper_views]
            assert view_names == ["gtfs_active_services", "gtfs_trip_stops"]
            rs = render_schema(
                sess, "How many trips run on 2026-05-01?", packing,
                max_tokens=4500, sample_rows=2, gtfs_views_first=False,
            )
            assert rs.text.startswith("Table ")
            assert "Table trips " in rs.text
            assert rs.text.index("Table ") < rs.text.index("Helper views:")


def test_html_table_cell_resolves_punctuation_and_duplicate_headers_via_sql_names(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()

    html = (
        "<html><body><table>\n"
        "  <tr><th>Zone</th><th>Area, ha</th><th>A = B</th><th>X | Y</th><th>Notes</th><th>Notes</th></tr>\n"
        "  <tr><td>Centar</td><td>12.5</td><td>7</td><td>ok</td><td></td><td>Second note</td></tr>\n"
        "</table></body></html>\n"
    ).encode("utf-8")
    src = _write_src(data_dir, "punct_dup.html", html, "S_HDUP")
    sources_map = {src.source_id: src}

    with SqlStore(data_dir, readers, tools, None) as sstore:
        mat = sstore.materialize(src)
        tname = mat.tables[0].name

        for col_sql, expected_loc_col in (
            ("area_ha", "area_ha"),
            ("a_b", "a_b"),
            ("x_y", "x_y"),
            ("notes_2", "notes_2"),
        ):
            with SqlSession([("S1", mat)]) as sess:
                res = sess.execute(f"SELECT _row, {col_sql} FROM {tname} WHERE zone = 'Centar'")
                assert res.ok and len(res.rows) == 1
                assert sess.provenance()[-1].locator == TableCell("1", 1, expected_loc_col)
                evs = sess.evidence_lines(sources_map, max_citations=5, max_claim_chars=180)
                assert evs
                for ev in evs:
                    assert evidence_problem(ev, sources_map, data_dir, readers) is None


def test_multi_table_markers_provenance_without_and_with_table_name(tmp_path: Path) -> None:
    from genai_skopje.locators import PageTable, PageTableRow
    from pdffixtures import positioned_pdf

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()

    # HTML with 2 tables: Table 1 has 1 row ([a]), Table 2 has 3 rows ([b] on row 3).
    html = (
        "<html><body>\n"
        "<table><tr><th>Zone</th><th>Trees</th></tr><tr><td>Z1</td><td>100 [a]</td></tr><tr><td>Z2</td><td>200</td></tr></table>\n"
        "<table><tr><th>Park</th><th>Stems</th></tr>"
        "<tr><td>P1</td><td>10</td></tr><tr><td>P2</td><td>20</td></tr><tr><td>P3</td><td>30 [b]</td></tr></table>\n"
        "</body></html>\n"
    ).encode("utf-8")
    # Note: make Table 1 have ONLY 1 data row so row 3 does not exist in Table 1!
    html = html.replace(b"<tr><td>Z2</td><td>200</td></tr>", b"")
    s_html = _write_src(data_dir, "two_tbls.html", html, "S_2H")

    # PDF with 2 tables on page 1: Table 1 has 2 data rows ([a] on row 1), Table 2 has 3 data rows ([b] on row 3).
    pdf = positioned_pdf([[
        (72, 750, "Zone"), (200, 750, "Trees"),
        (72, 734, "Z1"), (200, 734, "100 [a]"),
        (72, 718, "Z2"), (200, 718, "200"),
        (72, 660, "Park"), (200, 660, "Stems"),
        (72, 644, "P1"), (200, 644, "10"),
        (72, 628, "P2"), (200, 628, "20"),
        (72, 612, "P3"), (200, 612, "30 [b]"),
    ]])
    s_pdf = _write_src(data_dir, "two_tbls.pdf", pdf, "S_2P")
    sources_map = {s_html.source_id: s_html, s_pdf.source_id: s_pdf}

    with SqlStore(data_dir, readers, tools, None) as sstore:
        m_html = sstore.materialize(s_html)
        m_pdf = sstore.materialize(s_pdf)

        # Without `table_name` in SELECT across >1 tables: falls back to valid table header/table locator!
        with SqlSession([("S1", m_html)]) as sess_h1:
            sess_h1.execute("SELECT _row, marker FROM markers WHERE marker = '[b]'")
            assert sess_h1.provenance()[-1].locator == TableHeader("1")
            for ev in sess_h1.evidence_lines(sources_map, max_citations=5, max_claim_chars=180):
                assert evidence_problem(ev, sources_map, data_dir, readers) is None

        with SqlSession([("S1", m_pdf)]) as sess_p1:
            sess_p1.execute("SELECT _row, marker FROM markers WHERE marker = '[b]'")
            assert sess_p1.provenance()[-1].locator == PageTable(1, 1)
            for ev in sess_p1.evidence_lines(sources_map, max_citations=5, max_claim_chars=180):
                assert evidence_problem(ev, sources_map, data_dir, readers) is None

        # With `table_name` in SELECT: resolves to Table 2 row 3 (`table 2, row 3` / `page 1, table 2, row 3`)!
        with SqlSession([("S1", m_html)]) as sess_h2:
            sess_h2.execute("SELECT _row, table_name, marker FROM markers WHERE marker = '[b]'")
            assert sess_h2.provenance()[-1].locator == TableRow("2", 3)
            for ev in sess_h2.evidence_lines(sources_map, max_citations=5, max_claim_chars=180):
                assert evidence_problem(ev, sources_map, data_dir, readers) is None

        with SqlSession([("S1", m_pdf)]) as sess_p2:
            sess_p2.execute("SELECT _row, table_name, marker FROM markers WHERE marker = '[b]'")
            assert sess_p2.provenance()[-1].locator == PageTableRow(1, 2, 3)
            for ev in sess_p2.evidence_lines(sources_map, max_citations=5, max_claim_chars=180):
                assert evidence_problem(ev, sources_map, data_dir, readers) is None
