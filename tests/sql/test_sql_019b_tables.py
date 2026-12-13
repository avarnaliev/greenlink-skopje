"""Round 019b: HTML and PDF tables that are safe to build, keep their units and are never invented (decision of
25.11.2026)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from genai_skopje.config import load_reader_settings
from genai_skopje.dataset import Source
from genai_skopje.sql.store import SqlStore
from genai_skopje.tools.config import load_tool_settings


def _write_src(data_dir: Path, name: str, raw: bytes, sid: str) -> Source:
    rel = f"sources/{name}"
    full = data_dir / rel
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(raw)
    return Source(sid, rel, "test", name, "pub", "CC0", len(raw), hashlib.sha256(raw).hexdigest())


def _html_table(columns: int) -> bytes:
    # A wide table, then a normal one of two columns that must stay whatever happens to the wide one.
    return (
        "<html><body><p>Wide table.</p><table><tr>" + "<th>H</th>" * columns + "</tr><tr>"
        + "<td>1</td>" * columns + "</tr></table>"
        "<table><tr><th>Zone</th><th>Trees</th></tr><tr><td>North</td><td>10</td></tr></table></body></html>\n"
    ).encode("utf-8")


def test_html_table_wider_than_sqlite_allows_is_left_out_without_an_error(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    over = _write_src(data_dir, "over.html", _html_table(2001), "S_OVER")
    # 2000 columns pass the reader, but the SQL table adds its row number: one column too many for SQLite.
    edge = _write_src(data_dir, "edge.html", _html_table(readers.max_sqlite_columns), "S_EDGE")
    fits = _write_src(data_dir, "fits.html", _html_table(readers.max_sqlite_columns - 1), "S_FITS")

    with SqlStore(data_dir, readers, tools, None) as sstore:
        # The reader leaves the 2001 columns out; the store skips the 2000 columns; the normal table stays in both.
        assert [(t.name, len(t.columns)) for t in sstore.materialize(over).tables] == [("over", 3)]
        assert [(t.name, len(t.columns)) for t in sstore.materialize(edge).tables] == [("edge_2", 3)]
        fitted = sstore.materialize(fits)
        assert [(t.name, len(t.columns)) for t in fitted.tables] == [
            ("fits_1", readers.max_sqlite_columns), ("fits_2", 3),
        ]


def _bad_pdf() -> bytes:
    from pdffixtures import positioned_pdf

    # Four short lines whose layout text pads the far columns with spaces: over 200 characters only in layout mode.
    return positioned_pdf([[
        (72, 740, "Zone"), (520, 740, "Trees"),
        (72, 724, "North"), (520, 724, "10"),
        (72, 708, "South"), (520, 708, "20"),
        (72, 692, "East"), (520, 692, "30"),
    ]])


_BAD_HTML = b"<html><body><p>Green areas.</p><table><tr><th colspan='5000'>A</th></tr><tr><td>1</td></tr></table></body></html>\n"


def test_a_table_extraction_error_leaves_a_document_also_inside_a_zip(tmp_path: Path) -> None:
    import io
    import zipfile
    from dataclasses import replace

    from genai_skopje.readers import Input, ReadError
    from genai_skopje.readers.pdf import PDF, extract_pdf_tables

    data_dir = tmp_path / "data"
    readers = replace(load_reader_settings(), max_pdf_text_chars=200)
    tools = load_tool_settings()
    pdf_raw = _bad_pdf()
    # The document reads within the limit; only the layout text of the tables is over it.
    assert list(PDF.read(Input.from_bytes(pdf_raw, "bad.pdf"), readers))
    with pytest.raises(ReadError) as error:
        extract_pdf_tables(Input.from_bytes(pdf_raw, "bad.pdf"), readers)
    assert error.value.kind == "too_large"

    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("data.csv", "zone,trees\nNorth,10\nSouth,20\n")
        zf.writestr("bad.html", _BAD_HTML)
        zf.writestr("bad.pdf", pdf_raw)
    s_pdf = _write_src(data_dir, "bad.pdf", pdf_raw, "S_BPDF")
    s_html = _write_src(data_dir, "bad.html", _BAD_HTML, "S_BHTML")
    s_zip = _write_src(data_dir, "bad.zip", zbuf.getvalue(), "S_BZIP")

    with SqlStore(data_dir, readers, tools, None) as sstore:
        for src in (s_pdf, s_html):
            mat = sstore.materialize(src)
            assert mat.tables == () and mat.db_path is None
        zipped = sstore.materialize(s_zip)
        assert [t.member_path for t in zipped.tables] == ["data.csv"]
        assert zipped.has_documents is True


def test_a_pdf_layout_failure_or_an_sqlite_error_while_building_tables_leaves_a_document(
    tmp_path: Path, monkeypatch,
) -> None:
    import io
    import sqlite3
    import zipfile

    from pypdf import PageObject

    from genai_skopje.sql import store as store_module
    from pdffixtures import positioned_pdf

    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    readers, tools = load_reader_settings(), load_tool_settings()
    pdf_raw = positioned_pdf([[
        (72, 740, "Zone"), (220, 740, "Trees"),
        (72, 724, "North"), (220, 724, "10"),
        (72, 708, "South"), (220, 708, "20"),
    ]])
    two_tables = (
        b"<html><body><table><tr><th>Zone</th><th>Trees</th></tr><tr><td>North</td><td>10</td></tr></table>"
        b"<table><tr><th>Park</th><th>Area</th></tr><tr><td>Lake</td><td>4</td></tr></table></body></html>\n"
    )
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("data.csv", "zone,trees\nNorth,10\n")
        zf.writestr("two.html", two_tables)
    s_pdf = _write_src(data_dir, "layout.pdf", pdf_raw, "S_LPDF")
    s_zip = _write_src(data_dir, "two.zip", zbuf.getvalue(), "S_TZIP")

    real_extract = PageObject.extract_text

    def no_layout(self, *args, **kwargs):
        if kwargs.get("extraction_mode") == "layout":
            raise ValueError("layout failed")
        return real_extract(self, *args, **kwargs)

    real_grid = store_module._materialize_tabular_grid
    built: list[str] = []

    def second_fails(conn, raw_tname, *args, **kwargs):
        if built:
            raise sqlite3.OperationalError("too many columns")
        built.append(raw_tname)
        return real_grid(conn, raw_tname, *args, **kwargs)

    monkeypatch.setattr(PageObject, "extract_text", no_layout)
    monkeypatch.setattr(store_module, "_materialize_tabular_grid", second_fails)
    with SqlStore(data_dir, readers, tools, cache_dir) as sstore:
        mat = sstore.materialize(s_pdf)
        assert mat.tables == () and mat.db_path is None
        zipped = sstore.materialize(s_zip)
        assert [t.member_path for t in zipped.tables] == ["data.csv"] and zipped.has_documents is True
    assert built == ["two_1"]
    # The first table of the failed member was rolled back: a fresh store reads only the CSV from the cache.
    monkeypatch.undo()
    with SqlStore(data_dir, readers, tools, cache_dir) as again:
        cached = again.materialize(s_zip)
        assert [t.member_path for t in cached.tables] == ["data.csv"]
        with sqlite3.connect(cached.db_path) as conn:
            names = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        assert names == {"_sql_meta", "_sql_source", *(t.name for t in cached.tables)}


def test_units_stay_in_html_column_names_and_originals_while_footnotes_are_split_off(tmp_path: Path) -> None:
    from genai_skopje.sql.engine import SqlSession

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    html = (
        "<html><body><table>\n"
        "<tr><th>Zone</th><th>Area [m2]</th><th>Area [ha]</th><th>Share [%]</th><th>Surface m²</th>"
        "<th>Population 2021¹</th><th>Value*</th></tr>\n"
        "<tr><td>North</td><td>12000</td><td>1.2</td><td>40</td><td>300</td><td>5000</td><td>7</td></tr>\n"
        "<tr><td>South</td><td>8000</td><td>0.8</td><td>60</td><td>200</td><td>4000</td><td>9</td></tr>\n"
        "</table></body></html>\n"
    ).encode("utf-8")
    src = _write_src(data_dir, "units.html", html, "S_UNITS")

    with SqlStore(data_dir, readers, tools, None) as sstore:
        mat = sstore.materialize(src)
        table = mat.tables[0]
        cols = [(c.name, c.original, c.unit) for c in table.columns if c.name != "_row"]
        assert cols == [
            ("zone", "Zone", ""),
            ("area_m2", "Area [m2]", ""),
            ("area_ha", "Area [ha]", ""),
            ("share_pct", "Share [%]", "%"),
            ("surface_m2", "Surface m²", ""),
            ("population_2021", "Population 2021", ""),
            ("value", "Value", ""),
        ]
        with SqlSession([("S1", mat)]) as sess:
            rows = sess.execute(f"SELECT SUM(area_m2), SUM(area_ha), SUM(share_pct) FROM {table.name}").rows
            assert rows == ((20000, 2.0, 100),)


def test_a_pdf_table_without_a_header_keeps_its_first_row_in_the_sum(tmp_path: Path) -> None:
    from genai_skopje.sql.engine import SqlSession
    from pdffixtures import positioned_pdf

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    rows = [("Parks", "253", "42.2"), ("Gardens", "4", "0.7"), ("Squares", "12", "2.0"), ("Forests", "330", "55.1")]
    pdf_raw = positioned_pdf([[
        (72.0 + 150.0 * column, 740.0 - 16.0 * number, text)
        for number, cells in enumerate(rows) for column, text in enumerate(cells)
    ]])
    src = _write_src(data_dir, "parks.pdf", pdf_raw, "S_PARKS")

    with SqlStore(data_dir, readers, tools, None) as sstore:
        mat = sstore.materialize(src)
        [table] = mat.tables
        assert [c.name for c in table.columns] == ["_row", "col_1", "col_2", "col_3"]
        with SqlSession([("S1", mat)]) as sess:
            assert sess.execute(f"SELECT COUNT(*), SUM(col_2) FROM {table.name}").rows == ((4, 599),)


def test_one_letter_in_brackets_is_a_unit_of_the_column_and_one_digit_a_footnote(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    html = (
        "<html><body><table>\n"
        "<tr><th>Zone</th><th>Length [m]</th><th>Revenue [1]</th><th>Площина [м]</th></tr>\n"
        "<tr><td>North</td><td>120</td><td>500</td><td>30</td></tr>\n"
        "<tr><td>South</td><td>80</td><td>700</td><td>40</td></tr>\n"
        "</table></body></html>\n"
    ).encode("utf-8")
    src = _write_src(data_dir, "brackets.html", html, "S_BRACKETS")

    with SqlStore(data_dir, readers, tools, None) as sstore:
        [table] = sstore.materialize(src).tables
        cols = [(c.name, c.original) for c in table.columns if c.name != "_row"]
        assert cols[:3] == [("zone", "Zone"), ("length_m", "Length [m]"), ("revenue", "Revenue")]
        assert cols[3][1] == "Площина [м]"


def _positioned_rows(rows: list[tuple[str, ...]]) -> bytes:
    from pdffixtures import positioned_pdf

    return positioned_pdf([[
        (72.0 + 150.0 * column, 740.0 - 16.0 * number, text)
        for number, cells in enumerate(rows) for column, text in enumerate(cells)
    ]])


def test_a_pdf_header_with_a_year_or_years_for_headers_keeps_its_names_and_the_sum(tmp_path: Path) -> None:
    from genai_skopje.sql.engine import SqlSession

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    population = _positioned_rows([
        ("Municipality", "Population 2021"), ("Centar", "45412"), ("Aerodrom", "77735"), ("Karpos", "63760"),
    ])
    indicators = _positioned_rows([
        ("Indicator", "2019", "2020"), ("Parks", "10", "12"), ("Trees", "500", "520"), ("Squares", "3", "4"),
    ])
    s_pop = _write_src(data_dir, "population.pdf", population, "S_POP")
    s_ind = _write_src(data_dir, "indicators.pdf", indicators, "S_IND")

    with SqlStore(data_dir, readers, tools, None) as sstore:
        mat = sstore.materialize(s_pop)
        [table] = mat.tables
        assert [(c.name, c.sql_type) for c in table.columns] == [
            ("_row", "INTEGER"), ("municipality", "TEXT"), ("population_2021", "INTEGER"),
        ]
        assert table.row_count == 3
        mat = sstore.materialize(s_ind)
        [table] = mat.tables
        assert [c.name for c in table.columns] == ["_row", "indicator", "c_2019", "c_2020"]
        with SqlSession([("S1", mat)]) as sess:
            assert sess.execute(f"SELECT COUNT(*), SUM(c_2019) FROM {table.name}").rows == ((3, 513),)


def test_gtfs_service_ids_keep_the_type_of_trips_when_the_trips_view_is_off(tmp_path: Path) -> None:
    import io
    import zipfile

    from genai_skopje.sql.engine import SqlSession

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("routes.txt", "route_id,route_short_name,route_type\nR1,5A,3\n")
        zf.writestr("trips.txt", "route_id,service_id,trip_id\nR1,1,T1\n")
        zf.writestr("stop_times.txt", "trip_id,stop_id,departure_time,arrival_time\nT1,S1,08:00:00,08:00:00\n")
        zf.writestr("calendar_dates.txt", "service_id,date,exception_type\n1,20260501,1\nX,20260502,1\n")
    src = _write_src(data_dir, "gtfs.zip", zbuf.getvalue(), "S_GTFS")
    query = "SELECT typeof(service_id), service_id, iso_date FROM gtfs_active_services ORDER BY iso_date"

    with SqlStore(data_dir, readers, tools, None) as sstore:
        mat = sstore.materialize(src)
        # Off: what ef14f02, before round 019, gave for the same feed.
        with SqlSession([("S1", mat)], gtfs_trips_view=False) as off:
            assert [v[0] for v in off.helper_views] == ["gtfs_active_services", "gtfs_trip_stops"]
            assert off.execute(query).rows == (("integer", 1, "2026-05-01"), ("integer", 0, "2026-05-02"))
        # On: the round 019 rule, text when the service ids are not all whole numbers.
        with SqlSession([("S1", mat)], gtfs_trips_view=True) as on:
            assert on.execute(query).rows == (("text", "1", "2026-05-01"), ("text", "X", "2026-05-02"))


def test_the_gtfs_date_rule_names_the_real_views_and_only_when_they_exist(tmp_path: Path) -> None:
    import io
    import zipfile

    from genai_skopje.packing import load_packing_settings
    from genai_skopje.sql.engine import SqlSession
    from genai_skopje.sql.schema import render_schema

    data_dir = tmp_path / "data"
    readers, tools, packing = load_reader_settings(), load_tool_settings(), load_packing_settings()
    z_two = io.BytesIO()
    with zipfile.ZipFile(z_two, "w") as zf:
        for feed, trip, service in (("bus", "B1", "SB"), ("tram", "T1", "ST")):
            zf.writestr(f"{feed}/trips.txt", f"trip_id,service_id\n{trip},{service}\n")
            zf.writestr(f"{feed}/stop_times.txt", f"trip_id,stop_id\n{trip},S1\n")
            zf.writestr(f"{feed}/calendar_dates.txt", f"service_id,date,exception_type\n{service},20260501,1\n")
    z_no_stops = io.BytesIO()
    with zipfile.ZipFile(z_no_stops, "w") as zf:
        zf.writestr("trips.txt", "trip_id,service_id\nT1,WK\n")
        zf.writestr("calendar_dates.txt", "service_id,date,exception_type\nWK,20260501,1\n")
    s_two = _write_src(data_dir, "two_feeds.zip", z_two.getvalue(), "S_TWO")
    s_no_stops = _write_src(data_dir, "no_stops.zip", z_no_stops.getvalue(), "S_NOST")
    question = "How many trips run on 2026-05-01?"

    with SqlStore(data_dir, readers, tools, None) as sstore:
        with SqlSession([("S1", sstore.materialize(s_two))]) as sess:
            text = render_schema(sess, question, packing, max_tokens=4500, sample_rows=2).text
        for feed in ("bus", "tram"):
            assert (
                f"  Rule: trips on a date = {feed}_gtfs_trips JOIN {feed}_gtfs_active_services USING (service_id) "
                "WHERE iso_date = 'YYYY-MM-DD' (or service_date = YYYYMMDD)."
            ) in text
        assert " gtfs_trips JOIN" not in text

        with SqlSession([("S1", sstore.materialize(s_no_stops))]) as sess:
            assert [v[0] for v in sess.helper_views] == ["gtfs_active_services"]
            text = render_schema(sess, question, packing, max_tokens=4500, sample_rows=2).text
        assert "Helper views:" in text and "Rule:" not in text


def test_guard_a_value_of_only_a_footnote_stays_whole_and_a_damaged_zip_member_still_counts_as_failed(
    tmp_path: Path,
) -> None:
    import io
    import zipfile

    from genai_skopje.readers.html import strip_value_footnotes

    assert strip_value_footnotes(" [1] ") == ("[1]", ())
    assert strip_value_footnotes("1,250 [a]") == ("1,250", ("[a]",))

    data_dir = tmp_path / "data"
    readers, tools = load_reader_settings(), load_tool_settings()
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("data.csv", "zone,trees\nNorth,10\n")
        zf.writestr("broken.geojson", '{"type": "FeatureCollection", "features": [')
    src = _write_src(data_dir, "mixed.zip", zbuf.getvalue(), "S_MIXED")

    with SqlStore(data_dir, readers, tools, None) as sstore:
        mat = sstore.materialize(src)
        assert [t.member_path for t in mat.tables] == ["data.csv"] and mat.has_documents is False


def test_a_pdf_table_too_wide_for_sqlite_is_left_out_and_the_next_pdf_table_stays(tmp_path: Path) -> None:
    from dataclasses import replace

    from pdffixtures import positioned_pdf

    data_dir = tmp_path / "data"
    # Three columns and the row number are one over a limit of three; two columns and the row number fit.
    readers, tools = replace(load_reader_settings(), max_sqlite_columns=3), load_tool_settings()
    wide = [("Zone", "Trees", "Area"), ("North", "10", "1.5"), ("South", "20", "2.5"), ("East", "30", "3.5")]
    narrow = [("Park", "Trees"), ("Lake", "4"), ("City", "6"), ("Forest", "8")]
    pdf_raw = positioned_pdf([
        [(72.0 + 150.0 * column, 740.0 - 16.0 * number, text)
         for number, cells in enumerate(rows) for column, text in enumerate(cells)]
        for rows in (wide, narrow)
    ])
    src = _write_src(data_dir, "cols.pdf", pdf_raw, "S_COLS")

    with SqlStore(data_dir, readers, tools, None) as sstore:
        mat = sstore.materialize(src)
        assert [(t.name, t.sheet_name, len(t.columns)) for t in mat.tables] == [("cols_p2_t1", "2:1", 3)]


def _sqlite_error(code: int) -> "sqlite3.Error":
    import sqlite3

    error = sqlite3.OperationalError(f"error code {code}")
    error.sqlite_errorcode = code
    return error


_ZONES_HTML = (
    b"<html><body><table><tr><th>Zone</th><th>Trees</th></tr><tr><td>North</td><td>10</td></tr></table></body></html>\n"
)


@pytest.mark.parametrize("code", [
    "SQLITE_ERROR", "SQLITE_TOOBIG", "SQLITE_CONSTRAINT", "SQLITE_CONSTRAINT_UNIQUE", "SQLITE_MISMATCH", "SQLITE_RANGE",
    None,
])
def test_guard_an_sqlite_error_of_the_table_is_cached_as_no_tables(
    tmp_path: Path, monkeypatch, code: str | None,
) -> None:
    import sqlite3

    from genai_skopje.sql import store as store_module

    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    readers, tools = load_reader_settings(), load_tool_settings()
    src = _write_src(data_dir, "zones.html", _ZONES_HTML, "S_ZONES")

    def fails(*args, **kwargs):
        # Without a code the error is Python's own, such as too many columns.
        raise _sqlite_error(getattr(sqlite3, code)) if code else sqlite3.OperationalError("too many columns")

    monkeypatch.setattr(store_module, "_materialize_tabular_grid", fails)
    with SqlStore(data_dir, readers, tools, cache_dir) as sstore:
        mat = sstore.materialize(src)
    assert mat.tables == () and mat.db_path is None
    assert [path.suffix for path in (cache_dir / "sql").iterdir()] == [".notable"]
    monkeypatch.undo()
    with SqlStore(data_dir, readers, tools, cache_dir) as again:
        assert again.materialize(src).tables == ()


@pytest.mark.parametrize("code", [
    "SQLITE_FULL", "SQLITE_IOERR_WRITE", "SQLITE_BUSY", "SQLITE_LOCKED", "SQLITE_NOMEM", "SQLITE_READONLY",
    "SQLITE_READONLY_DBMOVED", "SQLITE_CANTOPEN", "SQLITE_CORRUPT", "SQLITE_CORRUPT_INDEX", "SQLITE_NOTADB",
    "SQLITE_INTERRUPT",
])
def test_an_sqlite_error_not_of_the_table_while_building_document_tables_is_raised_and_never_cached(
    tmp_path: Path, monkeypatch, code: str,
) -> None:
    import sqlite3

    from genai_skopje.sql import store as store_module

    data_dir = tmp_path / "data"
    cache_dir = tmp_path / "cache"
    readers, tools = load_reader_settings(), load_tool_settings()
    html = b"<html><body><table><tr><th>Zone</th><th>Trees</th></tr><tr><td>North</td><td>10</td></tr></table></body></html>\n"
    src = _write_src(data_dir, "zones.html", html, "S_ZONES")

    def fails(*args, **kwargs):
        raise _sqlite_error(getattr(sqlite3, code))

    monkeypatch.setattr(store_module, "_materialize_tabular_grid", fails)
    with SqlStore(data_dir, readers, tools, cache_dir) as sstore:
        with pytest.raises(sqlite3.OperationalError) as raised:
            sstore.materialize(src)
    assert raised.value.sqlite_errorcode == getattr(sqlite3, code)
    # Nothing is cached: no "no tables" mark and no database.
    assert list((cache_dir / "sql").iterdir()) == []
    monkeypatch.undo()
    with SqlStore(data_dir, readers, tools, cache_dir) as again:
        assert [t.name for t in again.materialize(src).tables] == ["zones"]


def test_a_deterministic_sqlite_error_leaves_no_tables_and_a_failed_rollback_raises_the_original_error() -> None:
    import sqlite3
    from contextlib import closing

    from genai_skopje.sql.store import _document_tables

    wide = "CREATE TABLE wide (" + ", ".join(f"c{i}" for i in range(2001)) + ")"
    with closing(sqlite3.connect(":memory:")) as conn:
        def too_many_columns():
            conn.execute("CREATE TABLE made (a)")
            conn.execute(wide)

        # A table SQLite refuses is no table: the one made before it is rolled back.
        assert _document_tables(conn, too_many_columns) == ([], True)
        assert conn.execute("SELECT name FROM sqlite_master").fetchall() == []

        def savepoint_gone():
            conn.execute("RELEASE document_tables")
            conn.execute(wide)

        # The rollback fails because the savepoint is gone: the error of the table is raised, not the rollback's.
        with pytest.raises(sqlite3.OperationalError, match="too many columns"):
            _document_tables(conn, savepoint_gone)


@pytest.mark.parametrize(("locator", "off", "on"), [
    # Off: numbered as before round 019, one line on from the first; on: never past the last line of the locator.
    ("Line", ((4, "a"), (5, "b"), (6, "c")), ((4, "a"), (4, "b"), (4, "c"))),
    ("Lines", ((4, "a"), (5, "b"), (6, "c")), ((4, "a"), (5, "b"), (5, "c"))),
    ("Section", ((4, "a"), (5, "b"), (6, "c")), ((4, "a"), (5, "b"), (5, "c"))),
])
def test_the_line_number_limit_of_document_passages_is_on_only_with_the_html_tables(
    locator: str, off: tuple, on: tuple,
) -> None:
    from genai_skopje.locators import Line, Lines, Section
    from genai_skopje.sql.documents import _segment_inner_piece

    loc = {"Line": Line(4), "Lines": Lines(4, 5), "Section": Section("Trees", 4, 5)}[locator]
    assert _segment_inner_piece(loc, "a\nb\nc", 600, html_tables=False)[0][3] == off
    assert _segment_inner_piece(loc, "a\nb\nc", 600, html_tables=True)[0][3] == on


def test_document_search_and_the_sql_html_tables_setting_switch_the_line_number_limit(tmp_path: Path) -> None:
    from dataclasses import replace

    from genai_skopje.answering.config import load_answering_settings
    from genai_skopje.locators import Line, Lines
    from genai_skopje.packing import SourceAlias, load_packing_settings
    from genai_skopje.retrieval.config import load_retrieval_settings
    from genai_skopje.retrieval.store import IndexStore
    from genai_skopje.sql.agent import _doc_config
    from genai_skopje.sql.documents import DocumentConfig, search_document_passages

    answering = load_answering_settings()
    assert answering.sql_html_tables is True and _doc_config(answering).html_tables is True
    assert _doc_config(replace(answering, sql_html_tables=False)).html_tables is False
    assert DocumentConfig().html_tables is True

    data_dir, cache_dir = tmp_path / "data", tmp_path / "cache"
    readers, tools = load_reader_settings(), load_tool_settings()
    # Two paragraphs on one source line make one passage of two text lines at line 1.
    html = b"<html><body><p>Trees in Centar: 450.</p><p>Trees in Karpos: 320.</p></body></html>\n"
    src = _write_src(data_dir, "trees.html", html, "S_TREES")
    aliases = (SourceAlias("S1", src.source_id, src.original_file, "html", None, ()),)
    with IndexStore(data_dir, readers, load_retrieval_settings(), cache_dir, tools) as istore, \
            SqlStore(data_dir, readers, tools, cache_dir) as sstore:
        mats = {src.source_id: sstore.materialize(src)}

        def located(on: bool) -> list:
            found = search_document_passages(
                "How many trees in Karpos?", aliases, mats, {src.source_id: src}, istore, load_packing_settings(),
                cfg=DocumentConfig(html_tables=on),
            )
            return [p.locator for p in found.passages]

        assert located(False) == [Lines(1, 2)]
        assert located(True) == [Line(1)]
