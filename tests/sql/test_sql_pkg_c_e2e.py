"""End-to-end SQL agent and schema integration tests for Package C (long tables, spatial functions, GTFS indexes)."""

import hashlib
import io
import json
from pathlib import Path

from answering.answerfixtures import chat, ready, run_settings
from genai_skopje.answering.prompts import load_prompts
from genai_skopje.answering.run import RunInputs, run_questions
from genai_skopje.budget import check_run_log
from genai_skopje.dataset import Question, Source
from genai_skopje.geo import wgs84_to_bng
from genai_skopje.locators import evidence_problem
from genai_skopje.model.server import ModelServer
from genai_skopje.sql.engine import SessionTable
from genai_skopje.sql.store import ColumnMeta, TableMeta
from model.fakeserver import FakeServer, fake  # noqa: F401 - fake is a fixture


def _write_source(data_dir: Path, name: str, raw: bytes, sid: str) -> Source:
    rel = f"sources/{name}"
    full = data_dir / rel
    full.parent.mkdir(parents=True, exist_ok=True)
    full.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    return Source(sid, rel, "test", name, "pub", "CC0", len(raw), sha)


def _sql_reply(payload: dict) -> dict:
    return chat(json.dumps(payload, ensure_ascii=False))


def _run_one(
    tmp_path: Path, fake_srv: FakeServer, sources: list[Source], question: Question, *replies: dict,
    sub: str = "run", **answering_overrides: object,
) -> tuple[int, dict, list[dict]]:
    data_dir = tmp_path / "data"
    out_dir = tmp_path / sub
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {s.source_id: s for s in sources}
    ready(fake_srv, *replies)
    settings = run_settings(fake_srv.url, agent=True, sql_agent=True, **answering_overrides)
    inputs = RunInputs(
        data_dir, tmp_path / f"cache_{sub}", manifest, settings, load_prompts(), "a" * 40, "gpu", "plat",
    )
    out = io.StringIO()
    code = run_questions(
        [question], inputs, ModelServer(settings.model), out_dir / "run.jsonl",
        out_dir / "predictions.json", out, sleep=lambda _s: None,
    )
    preds_path = out_dir / "predictions.json"
    preds = json.loads(preds_path.read_text(encoding="utf-8")) if preds_path.is_file() else {}
    log_lines = [json.loads(line) for line in (out_dir / "run.jsonl").read_text(encoding="utf-8").splitlines()]
    if code == 0:
        assert check_run_log(out_dir / "run.jsonl") == []
    return code, preds, log_lines


def _stub_session_table(col_names: tuple[str, ...]) -> SessionTable:
    cols = tuple(ColumnMeta(c, "REAL" if c != "_row" else "INTEGER", c) for c in col_names)
    meta = TableMeta("tbl", "tbl", "csv_row", 5, cols)
    return SessionTable("tbl", "S1", "SRC1", "tbl.csv", meta)


def test_has_spatial_columns_and_spatial_schema_note_unit() -> None:
    from genai_skopje.sql.spatial import SPATIAL_SCHEMA_NOTE, has_spatial_columns

    assert "ST_Distance" in SPATIAL_SCHEMA_NOTE
    assert "ST_Contains" in SPATIAL_SCHEMA_NOTE
    assert "ST_PointInPolygon" in SPATIAL_SCHEMA_NOTE
    assert "ST_Area" in SPATIAL_SCHEMA_NOTE

    assert has_spatial_columns([_stub_session_table(("_row", "zone", "geom"))]) is True
    assert has_spatial_columns([_stub_session_table(("_row", "zone", "geom_wkt"))]) is True
    assert has_spatial_columns([_stub_session_table(("_row", "zone", "wkt"))]) is True
    assert has_spatial_columns([_stub_session_table(("_row", "stop_id", "stop_lat", "stop_lon"))]) is True
    assert has_spatial_columns([_stub_session_table(("_row", "id", "latitude", "longitude"))]) is True
    assert has_spatial_columns([_stub_session_table(("_row", "id", "site_easting", "site_northing"))]) is True
    assert has_spatial_columns([_stub_session_table(("_row", "id", "x", "y"))]) is True
    assert has_spatial_columns([_stub_session_table(("_row", "id", "coord_x", "coord_y"))]) is True

    assert has_spatial_columns([]) is False
    assert has_spatial_columns([_stub_session_table(("_row", "park", "trees"))]) is False
    assert has_spatial_columns([_stub_session_table(("_row", "id", "stop_lat"))]) is False
    assert has_spatial_columns([_stub_session_table(("_row", "id", "x"))]) is False


def test_e2e_sql_agent_long_table_wide_view_and_auto_provenance(tmp_path: Path, fake: FakeServer) -> None:
    data_dir = tmp_path / "data"
    csv_bytes = (
        b"district,year,co2_kt\n"
        b"North,2020,120.5\n"
        b"North,2021,115.0\n"
        b"North,2022,110.0\n"
        b"North,2023,98.5\n"
        b"South,2020,80.0\n"
        b"South,2021,82.0\n"
        b"South,2022,79.0\n"
        b"South,2023,75.0\n"
    )
    s1 = _write_source(data_dir, "district_emissions.csv", csv_bytes, "SRC_LONG")
    q = Question(
        "q_long", "c1", "emissions",
        "By how many kt did North's CO2 emissions change from 2020 to 2023?",
        "Give a complete sentence.",
        ("SRC_LONG",),
    )

    code, preds, log = _run_one(
        tmp_path, fake, [s1], q,
        _sql_reply({
            "action": "sql",
            "query": "SELECT district, co2_kt_2023 - co2_kt_2020 AS change_kt FROM district_emissions_wide WHERE district = 'North'",
        }),
        _sql_reply({
            "action": "answer",
            "text": "North's CO2 emissions changed by -22.0 kt (decreasing by 22.0 kt) from 2020 to 2023.",
        }),
        sub="run_cap20",
        sql_long_view_max_rows=20,
    )

    assert code == 0
    first_prompt = fake.bodies("/api/chat")[0]["messages"][1]["content"]
    assert "years are rows in column year" in first_prompt
    assert "district_emissions_wide" in first_prompt
    assert "Spatial SQLite functions" not in first_prompt
    assert "-22.0 kt" in preds["q_long"]["answer"]
    assert len(preds["q_long"]["evidence"]) >= 1
    for ev in preds["q_long"]["evidence"]:
        assert evidence_problem(ev, {"SRC_LONG": s1}, data_dir, run_settings().readers) is None
    ans_entry = next(e for e in log if e["type"] == "answer")
    assert ans_entry["counters"]["sql_ok"] == 1


def test_e2e_sql_agent_long_view_max_rows_threshold_propagates(tmp_path: Path, fake: FakeServer) -> None:
    data_dir = tmp_path / "data"
    csv_bytes = (
        b"district,year,co2_kt\n"
        b"North,2020,120.5\n"
        b"North,2021,115.0\n"
        b"North,2022,110.0\n"
        b"North,2023,98.5\n"
        b"South,2020,80.0\n"
        b"South,2021,82.0\n"
        b"South,2022,79.0\n"
        b"South,2023,75.0\n"
    )
    s1 = _write_source(data_dir, "district_emissions.csv", csv_bytes, "SRC_LONG")
    q = Question(
        "q_long_cap", "c1", "emissions",
        "By how many kt did North's CO2 emissions change from 2020 to 2023?",
        "Give a complete sentence.",
        ("SRC_LONG",),
    )
    code_no_view, _, _ = _run_one(
        tmp_path, fake, [s1], q,
        _sql_reply({
            "action": "sql",
            "query": (
                "SELECT MIN(_row) AS r, MAX(CASE WHEN year = 2023 THEN co2_kt END) - "
                "MAX(CASE WHEN year = 2020 THEN co2_kt END) AS change_kt "
                "FROM district_emissions WHERE district = 'North'"
            ),
        }),
        _sql_reply({
            "action": "answer",
            "text": "North's CO2 emissions changed by -22.0 kt from 2020 to 2023.",
        }),
        sub="run_cap4",
        sql_long_view_max_rows=4,
    )
    assert code_no_view == 0
    prompt_cap4 = fake.bodies("/api/chat")[0]["messages"][1]["content"]
    assert "years are rows in column year" in prompt_cap4
    assert "district_emissions_wide" not in prompt_cap4


def test_e2e_sql_agent_spatial_join_geojson_and_stops_with_provenance(tmp_path: Path, fake: FakeServer) -> None:
    data_dir = tmp_path / "data"
    lon_in, lat_in = -0.1276, 51.5072
    lon_out, lat_out = -0.0900, 51.5200
    e_in, n_in = wgs84_to_bng(lon_in, lat_in)

    gj_doc = {
        "type": "FeatureCollection",
        "crs": {"type": "name", "properties": {"name": "EPSG:27700"}},
        "features": [
            {
                "type": "Feature",
                "properties": {"zone_code": "Z1", "zone_name": "Westminster Core"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[
                        [e_in - 100.0, n_in - 100.0],
                        [e_in + 100.0, n_in - 100.0],
                        [e_in + 100.0, n_in + 100.0],
                        [e_in - 100.0, n_in + 100.0],
                        [e_in - 100.0, n_in - 100.0],
                    ]],
                },
            },
        ],
    }
    stops_csv = (
        f"stop_id,stop_name,stop_lat,stop_lon\n"
        f"S100,Whitehall,{lat_in},{lon_in}\n"
        f"S200,Moorgate,{lat_out},{lon_out}\n"
    ).encode("utf-8")
    s_gj = _write_source(data_dir, "zones.geojson", json.dumps(gj_doc).encode("utf-8"), "SRC_ZONES")
    s_st = _write_source(data_dir, "bus_stops.csv", stops_csv, "SRC_STOPS")
    q = Question(
        "q_spat", "c1", "transit",
        "Which bus stop lies inside Westminster Core and what is the zone's area in square metres?",
        "Give one complete sentence.",
        ("SRC_ZONES", "SRC_STOPS"),
    )

    code, preds, _ = _run_one(
        tmp_path, fake, [s_gj, s_st], q,
        _sql_reply({
            "action": "sql",
            "query": (
                "SELECT z._row AS z_row, b._row AS b_row, b.stop_name, ROUND(ST_Area(z.geom), 1) AS area_m2 "
                "FROM zones z JOIN bus_stops b "
                "ON ST_Contains(z.geom, ST_Point(b.stop_lon, b.stop_lat, 4326)) = 1 "
                "WHERE z.zone_name = 'Westminster Core'"
            ),
        }),
        _sql_reply({
            "action": "answer",
            "text": "The Whitehall bus stop lies inside Westminster Core, which has an area of 40000.0 square metres.",
        }),
    )

    assert code == 0
    first_prompt = fake.bodies("/api/chat")[0]["messages"][1]["content"]
    assert "Spatial SQLite functions" in first_prompt
    assert "ST_Contains" in first_prompt and "ST_PointInPolygon" in first_prompt and "ST_Distance" in first_prompt
    assert "geom (TEXT)" in first_prompt
    # Wide (>8 cols) spatial table hides raw WKT from Sample lines so sample tokens stay compact.
    for line in first_prompt.splitlines():
        if line.strip().startswith("Sample:"):
            assert "geom=SRID=" not in line
    assert "Whitehall" in preds["q_spat"]["answer"] and "40000.0" in preds["q_spat"]["answer"]
    manifest = {"SRC_ZONES": s_gj, "SRC_STOPS": s_st}
    cited_sids = {ev.split(" | ")[0] for ev in preds["q_spat"]["evidence"]}
    assert cited_sids == {"SRC_ZONES", "SRC_STOPS"}
    for ev in preds["q_spat"]["evidence"]:
        assert evidence_problem(ev, manifest, data_dir, run_settings().readers) is None


def test_e2e_sql_agent_context_crs_propagates_to_spatial_functions(tmp_path: Path, fake: FakeServer) -> None:
    data_dir = tmp_path / "data"
    csv_raw = (
        b"plot_id,wkt\n"
        b"P1,\"POLYGON ((530000 180000, 530030 180000, 530030 180020, 530000 180020, 530000 180000))\"\n"
    )
    s_wkt = _write_source(data_dir, "plots_wkt.csv", csv_raw, "SRC_WKT")
    q = Question(
        "q_ctx_crs", "c1", "plots",
        "What is the area of plot P1 in square metres?",
        "Coordinates in plots_wkt.csv are in EPSG:27700 (metres).",
        ("SRC_WKT",),
    )

    code, preds, _ = _run_one(
        tmp_path, fake, [s_wkt], q,
        _sql_reply({
            "action": "sql",
            "query": "SELECT _row, plot_id, ST_Area(wkt) AS area_m2 FROM plots_wkt WHERE plot_id = 'P1'",
        }),
        _sql_reply({
            "action": "answer",
            "text": "Using EPSG:27700 from the question context, the area of plot P1 is 600.0 square metres.",
        }),
    )

    assert code == 0
    second_prompt = fake.bodies("/api/chat")[1]["messages"][1]["content"]
    assert "1 | P1 | 600.0" in second_prompt
    assert "600.0" in preds["q_ctx_crs"]["answer"]
    for ev in preds["q_ctx_crs"]["evidence"]:
        assert evidence_problem(ev, {"SRC_WKT": s_wkt}, data_dir, run_settings().readers) is None


def test_e2e_sql_agent_package_c_switches_false_match_baseline_4904b72(tmp_path: Path, fake: FakeServer) -> None:
    data_dir = tmp_path / "data"
    csv_bytes = (
        b"district,year,co2_kt\n"
        b"North,2020,120.5\n"
        b"North,2023,98.5\n"
        b"South,2020,80.0\n"
        b"South,2023,75.0\n"
    )
    gj_doc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"zone_name": "North", "code": "Z01"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [[[21.42, 41.99], [21.43, 41.99], [21.43, 42.00], [21.42, 42.00], [21.42, 41.99]]],
                },
            },
        ],
    }
    s_long = _write_source(data_dir, "district_emissions.csv", csv_bytes, "SRC_L")
    s_gj = _write_source(data_dir, "zones.geojson", json.dumps(gj_doc).encode("utf-8"), "SRC_G")
    q = Question(
        "q_off", "c1", "off",
        "What is the code of the North zone?",
        "",
        ("SRC_L", "SRC_G"),
    )

    code, preds, log = _run_one(
        tmp_path, fake, [s_long, s_gj], q,
        # Turn 1: ST_Area is NOT registered when sql_spatial_functions=False!
        _sql_reply({"action": "sql", "query": "SELECT ST_Area('SRID=27700;POLYGON ((0 0, 1 0, 1 1, 0 0))') FROM zones"}),
        # Turn 2: model queries ordinary columns from 4904b72 baseline.
        _sql_reply({"action": "sql", "query": "SELECT _row, code FROM zones WHERE zone_name = 'North'"}),
        _sql_reply({"action": "answer", "text": "The code of the North zone is Z01."}),
        sub="off_run",
        sql_long_tables=False,
        sql_long_table_views=False,
        sql_spatial_functions=False,
        sql_gtfs_indexes=False,
    )

    assert code == 0
    first_prompt = fake.bodies("/api/chat")[0]["messages"][1]["content"]
    assert "Spatial SQLite functions" not in first_prompt
    assert "years are rows in column year" not in first_prompt
    assert "district_emissions_wide" not in first_prompt
    assert "geom (TEXT)" not in first_prompt
    ans_entry = next(e for e in log if e["type"] == "answer")
    assert ans_entry["counters"]["sql_errors"] == 1
    assert "Z01" in preds["q_off"]["answer"]


def test_c31_e2e_eav_and_geodesic_settings_propagate_from_answering_to_sql_session(
    tmp_path: Path, fake: FakeServer
) -> None:
    data_dir = tmp_path / "data"
    eav_csv = (
        b"asset_id,metric,val\n"
        b"A1,Height,12.5\n"
        b"A1,Width,4.0\n"
        b"A2,Height,15.0\n"
        b"A2,Width,5.0\n"
    )
    s_eav = _write_source(data_dir, "assets_eav.csv", eav_csv, "SRC_EAV")
    q = Question(
        "q_c31", "c1", "assets",
        "What is the Height of A1?",
        "",
        ("SRC_EAV",),
    )

    # Raising `sql_long_eav_min_avg_keys` to 3.0 suppresses EAV detection on a 2-key table (proving cache & session wiring).
    code_strict, preds_strict, _ = _run_one(
        tmp_path, fake, [s_eav], q,
        _sql_reply({"action": "sql", "query": "SELECT _row, val FROM assets_eav WHERE asset_id = 'A1' AND metric = 'Height'"}),
        _sql_reply({"action": "answer", "text": "The Height of A1 is 12.5."}),
        sub="c31_strict",
        sql_long_eav_min_avg_keys=3.0,
        sql_spatial_geodesic_fine_pairs=0,
    )
    assert code_strict == 0
    prompt_strict = fake.bodies("/api/chat")[0]["messages"][1]["content"]
    assert "one row per (asset_id, metric)" not in prompt_strict
    assert "12.5" in preds_strict["q_c31"]["answer"]

    # Default `sql_long_eav_min_avg_keys = 2.0` on the exact same cached source detects the 2-key EAV table!
    (tmp_path / "c31_strict" / "run.jsonl").unlink()
    (tmp_path / "c31_strict" / "predictions.json").unlink()
    code_def, _, _ = _run_one(
        tmp_path, fake, [s_eav], q,
        _sql_reply({"action": "sql", "query": "SELECT _row, val FROM assets_eav WHERE asset_id = 'A1' AND metric = 'Height'"}),
        _sql_reply({"action": "answer", "text": "The Height of A1 is 12.5."}),
        sub="c31_strict",  # shares the exact same SQLite source cache directory!
        sql_long_eav_min_avg_keys=2.0,
    )
    assert code_def == 0
    prompt_def = fake.bodies("/api/chat")[-2]["messages"][1]["content"]
    assert "one row per (asset_id, metric)" in prompt_def
